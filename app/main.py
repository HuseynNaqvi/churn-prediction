import json
from pathlib import Path
import joblib
from fastapi import FastAPI
import pandas as pd
from app.schemas import CustomerData

MODELS_DIR = Path(__file__).resolve().parent.parent / 'models'

pipeline = joblib.load(MODELS_DIR/ 'churn_pipeline.joblib')
with open(MODELS_DIR / 'threshold.json') as f:
    threshold = json.load(f)['threshold']

app = FastAPI(title='Churn Prediction API')

@app.get('/health')
def health():
    return {'status':'ok'}

@app.post('/predict')
def predict(customer: CustomerData):
    data = pd.DataFrame([customer.model_dump()])
    probs = float(pipeline.predict_proba(data)[:,1][0])
    return {
        'churn probability' : round(probs, 4),
        'flagged' : bool(probs >= threshold),
        'threshold' : threshold,
    }