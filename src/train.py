# src/train.py

import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

from preprocess import load_data, preprocess_data

def train_model(data_path):
    df = load_data(data_path)
    X, y, scaler = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_res, y_train_res)

    joblib.dump(model, "../models/model.pkl")
    joblib.dump(scaler, "../models/scaler.pkl")

    print("Model trained and saved!")

    return model, scaler