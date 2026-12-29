import sys
import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from forecast import validate_history,predict,INPUT_COLUMNS,load_scaler

class ForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=pd.read_csv(ROOT/"dataset/hourly_weather.csv.gz",parse_dates=["timestamp"])
        cls.p=pd.read_csv(ROOT/"results/test_predictions.csv.gz",parse_dates=["timestamp"])
        cls.stamp=cls.p.timestamp.iloc[0]
        cls.hist=cls.d[(cls.d.timestamp<cls.stamp)&(cls.d.timestamp>=cls.stamp-pd.Timedelta(hours=24))][INPUT_COLUMNS].copy()
    def test_valid(self):
        self.assertEqual(validate_history(self.hist).shape,(24,7))
    def test_short(self):
        with self.assertRaises(ValueError): validate_history(self.hist.iloc[:-1])
    def test_unsorted(self):
        with self.assertRaises(ValueError): validate_history(self.hist.iloc[::-1])
    def test_non_numeric(self):
        h=self.hist.copy(); h.loc[h.index[0],"temperature"]=np.nan
        with self.assertRaises(ValueError): validate_history(h)
    def test_out_of_range(self):
        h=self.hist.copy(); h.loc[h.index[0],"humidity"]=101
        with self.assertRaises(ValueError): validate_history(h)
    def test_spacing(self):
        h=self.hist.copy(); h.loc[h.index[1],"timestamp"]+=pd.Timedelta(minutes=10)
        with self.assertRaises(ValueError): validate_history(h)
    def test_missing_columns(self):
        with self.assertRaises(ValueError): validate_history(self.hist.drop(columns="pressure"))
    def test_model_matches_stored_heldout_inference(self):
        for name in ("baseline","improved"):
            model=tf.keras.models.load_model(ROOT/f"models/{name}_lstm.keras",compile=False)
            self.assertAlmostEqual(predict(model,self.hist),self.p[name].iloc[0],places=3)
    def test_chronological_partition(self):
        t=self.d.groupby("split").timestamp.agg(["min","max"])
        self.assertLess(t.loc["train","max"],t.loc["validation","min"])
        self.assertLess(t.loc["validation","max"],t.loc["test","min"])
        self.assertGreaterEqual(self.p.timestamp.min(),t.loc["test","min"])
    def test_scaler_fit_training_only(self):
        from forecast import FEATURES
        train=self.d.loc[self.d.split=="train",FEATURES].dropna()
        mean,scale=load_scaler()
        np.testing.assert_allclose(mean,train.mean().values,atol=2e-5)
        np.testing.assert_allclose(scale,train.std(ddof=0).values,atol=2e-5)
    def test_metrics(self):
        compare=pd.read_csv(ROOT/"results/model_comparison.csv").set_index("model")
        for n in compare.index:
            delta=self.p[n]-self.p.actual
            self.assertAlmostEqual(abs(delta).mean(),compare.loc[n,"MAE"],places=5)
            self.assertAlmostEqual(np.sqrt((delta**2).mean()),compare.loc[n,"RMSE"],places=5)
if __name__=="__main__": unittest.main()
