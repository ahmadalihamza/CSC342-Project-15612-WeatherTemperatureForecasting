import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
at=AppTest.from_file("app.py",default_timeout=90)
at.run()
for page in ["Overview","Forecast Studio","Dataset Explorer","Model Performance","Architecture"]:
    if page!="Overview":
        at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [(x.message) for x in at.exception]
    print("PASS",page,flush=True)
