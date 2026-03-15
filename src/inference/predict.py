import joblib
import pandas as pd

from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]

class Predictor:

    def __init__(self):

        self.model = joblib.load(ROOT_DIR / "models" / "bank_model.pkl")

    def predict(self, data_dict):

        df = pd.DataFrame([data_dict])

        result = self.model.predict(df)

        return int(result[0])