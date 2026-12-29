# Publish on GitHub and deploy (required for full submission)

The project is locally complete and deploy-ready; public deployment is not claimed until verified.

1. Create a new public repository at https://github.com/new named **CSC342-Project-15612-WeatherTemperatureForecasting** under your own GitHub account. Grant ChatGPT GitHub integration access if asking it to finalize publication. If publishing manually, create an empty repository (no README) to avoid an initial merge.
2. Extract the submission ZIP, open PowerShell or terminal in the project directory and run:
   ```bash
   git init -b main
   git add .
   git commit -m "Implement CSC342 LSTM weather forecasting project"
   git remote add origin https://github.com/ahmadalihamza/CSC342-Project-15612-WeatherTemperatureForecasting.git
   git push -u origin main
   ```
   If the GitHub repo already has a README, clone it separately and copy the project files into the clone, then commit and push instead. Do not force push.
3. Open https://share.streamlit.io/ and sign in with your GitHub account.
4. Select Create app / Deploy a public app from GitHub. Choose the new repository, main branch, and app.py. In advanced settings select Python 3.12 if available.
5. Deploy, wait for installation and test Overview, Forecast Studio with a historical date, Dataset Explorer, Model Performance and Architecture.
6. Copy the **actual** live URL. Update README.md and the project report (the report can be regenerated using generate_report.py (install reportlab first) after setting the two environment variables GITHUB_URL and STREAMLIT_URL). Do not submit URLs until they are verified. Commit the updated README/report.
7. Fill your submission row (15612) in the sheet or the instructor's submission system with GitHub URL, live Streamlit URL and report PDF.
8. Keep the app online and be ready to wake it if sleeping before viva.

No payments, secret keys, databases or external forecasting API are required.
