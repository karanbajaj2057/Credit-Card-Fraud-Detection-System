# src/predict.py

import joblib
import numpy as np

def load_model():
    model = joblib.load("../models/model.pkl")
    scaler = joblib.load("../models/scaler.pkl")
    return model, scaler

def predict(sample_data):
    model, scaler = load_model()

    sample_scaled = scaler.transform(sample_data)
    prediction = model.predict(sample_scaled)

    return prediction