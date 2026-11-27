import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="MLOps FastAPI Model")
model = joblib.load("model.joblib")
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


class PredictionInput(BaseModel):
    feature_1: float = 5.1
    feature_2: float = 3.5


@app.get("/")
def health_check():
    return {"status": "healthy", "message": "FastAPI ML model is running"}


@app.post("/predict")
def predict(data: PredictionInput):
    features = np.array([[data.feature_1, data.feature_2]])
    pred_idx = int(model.predict(features)[0])
    return {
        "prediction_id": pred_idx,
        "prediction_label": CLASS_NAMES[pred_idx],
    }
