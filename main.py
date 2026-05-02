# =========================================================
# Credit Card Fraud Detection - Robust Main Pipeline
# =========================================================

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Try importing SMOTE safely
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False


# =========================================================
# CONFIG
# =========================================================
DATA_PATH = "data/creditcard.csv"
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================
def load_data(path):
    if not os.path.exists(path):
        print(f"❌ ERROR: Dataset not found at '{path}'")
        print("👉 Download from Kaggle and place it inside data/ folder")
        sys.exit(1)

    print("📥 Loading dataset...")
    df = pd.read_csv(path)

    if df.empty:
        print("❌ ERROR: Dataset is empty")
        sys.exit(1)

    if "Class" not in df.columns:
        print("❌ ERROR: Target column 'Class' not found")
        sys.exit(1)

    print(f"✅ Dataset loaded successfully: {df.shape}")
    return df


# =========================================================
# PREPROCESSING
# =========================================================
def preprocess(df):
    print("⚙️ Preprocessing...")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler


# =========================================================
# HANDLE IMBALANCE
# =========================================================
def handle_imbalance(X_train, y_train):
    print("⚖️ Handling imbalance...")

    print("Before:\n", y_train.value_counts())

    if SMOTE_AVAILABLE:
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        print("After SMOTE:\n", y_res.value_counts())
        return X_res, y_res
    else:
        print("⚠️ SMOTE not installed. Using original data.")
        return X_train, y_train


# =========================================================
# TRAIN MODEL
# =========================================================
def train_model(X_train, y_train):
    print("🤖 Training model...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    print("✅ Training complete")

    return model


# =========================================================
# EVALUATE MODEL
# =========================================================
def evaluate_model(model, X_test, y_test):
    print("📊 Evaluating...")

    y_pred = model.predict(X_test)

    print("\n📋 Classification Report:\n")
    print(classification_report(y_test, y_pred))

    acc = accuracy_score(y_test, y_pred)
    print(f"🎯 Accuracy: {acc:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()

    print(f"📸 Saved: {cm_path}")


# =========================================================
# SAVE ARTIFACTS
# =========================================================
def save_artifacts(model, scaler):
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print(f"💾 Model saved → {MODEL_PATH}")
    print(f"💾 Scaler saved → {SCALER_PATH}")


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    print("🚀 Starting Fraud Detection Pipeline...\n")

    # Load
    df = load_data(DATA_PATH)

    # Preprocess
    X, y, scaler = preprocess(df)

    # Split
    print("🔀 Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Imbalance handling
    X_train_res, y_train_res = handle_imbalance(X_train, y_train)

    # Train
    model = train_model(X_train_res, y_train_res)

    # Evaluate
    evaluate_model(model, X_test, y_test)

    # Save
    save_artifacts(model, scaler)

    print("\n🎉 Pipeline completed successfully!")


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n❌ Unexpected Error:", str(e))
        sys.exit(1)