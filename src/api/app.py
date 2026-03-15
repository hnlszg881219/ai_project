from fastapi import FastAPI
from src.inference.predict import Predictor

app = FastAPI()

predictor = Predictor()


@app.get("/")
def health():

    return {"status": "ok"}


@app.post("/predict")
def predict(data: dict):

    result = predictor.predict(data)

    return {"prediction": result}