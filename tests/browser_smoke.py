"""Optional browser smoke test (requires playwright and Chromium; app must run on 8502)."""
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
pages={"Overview":"overview","Forecast Studio":"forecast","Dataset Explorer":"dataset","Model Performance":"performance","Architecture":"architecture"}
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=__import__("os").environ.get("CHROME_PATH"),headless=True,args=["--no-sandbox"])
    page=browser.new_page(viewport={"width":1440,"height":1400},device_scale_factor=1)
    page.goto("http://127.0.0.1:8502/",wait_until="domcontentloaded",timeout=60000)
    page.get_by_text("Weather temperature forecasting",exact=True).wait_for(timeout=90000)
    for label,filename in pages.items():
        if label!="Overview":
            page.get_by_text(label,exact=True).first.click()
        expected={"Overview":"Weather temperature forecasting","Forecast Studio":"Forecast studio","Dataset Explorer":"Explore the Jena climate record","Model Performance":"Model performance","Architecture":"Architecture and methodology"}[label]
        page.get_by_role("heading",name=expected,exact=True).wait_for(timeout=60000)
        if label=="Forecast Studio": page.get_by_text("Predicted next hour",exact=True).wait_for(timeout=60000)
        page.wait_for_timeout(1200)
        assert page.locator('[data-testid="stException"]').count()==0, page.locator('[data-testid="stException"]').all_text_contents()
        page.screenshot(path=str(ROOT/"screenshots"/f"{filename}.png"),full_page=True)
        print(f"PASS: {label}",flush=True)
    page.get_by_text("Forecast Studio",exact=True).first.click()
    page.get_by_text("Upload 24 hourly readings",exact=True).click()
    page.get_by_text("Upload hourly observations",exact=True).wait_for(timeout=60000)
    import pandas as pd
    d=pd.read_csv(ROOT/"dataset/hourly_weather.csv.gz",parse_dates=["timestamp"])
    pred=pd.read_csv(ROOT/"results/test_predictions.csv.gz",parse_dates=["timestamp"])
    stamp=pred.timestamp.iloc[0]
    sample=d[(d.timestamp<stamp)&(d.timestamp>=stamp-pd.Timedelta(hours=24))][["timestamp","temperature","pressure","humidity","wind"]].to_csv(index=False)
    page.locator('input[type=file]').set_input_files({"name":"valid.csv","mimeType":"text/csv","buffer":sample.encode()})
    page.get_by_text("Predicted next hour",exact=True).wait_for(timeout=60000)
    assert page.locator('[data-testid="stException"]').count()==0
    page.screenshot(path=str(ROOT/"screenshots"/"upload_forecast.png"))
    print("PASS: CSV upload inference",flush=True)
    page.locator('input[type=file]').set_input_files({"name":"invalid.csv","mimeType":"text/csv","buffer":b"bad,column\n1,2\n"})
    page.get_by_text("Required columns:",exact=False).wait_for(timeout=60000)
    print("PASS: invalid CSV validation",flush=True)
    browser.close()
