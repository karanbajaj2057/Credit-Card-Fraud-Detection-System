# ============================================
# Credit Card Fraud Detection - EDA Script
# ============================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create output directory
os.makedirs("../outputs", exist_ok=True)

sns.set(style="whitegrid")

# --------------------------------------------
# 1. Load Dataset
# --------------------------------------------
print("Loading dataset...")
df = pd.read_csv("../data/creditcard.csv")

print("\nDataset Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())

# --------------------------------------------
# 2. Basic Information
# --------------------------------------------
print("\nDataset Info:\n")
print(df.info())

print("\nStatistical Summary:\n")
print(df.describe())

# --------------------------------------------
# 3. Missing Values
# --------------------------------------------
print("\nMissing Values:\n")
print(df.isnull().sum())

# --------------------------------------------
# 4. Class Distribution
# --------------------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=df)
plt.title("Fraud vs Normal Transactions")
plt.savefig("../outputs/class_distribution.png")
plt.close()

print("\nClass Distribution:\n", df['Class'].value_counts(normalize=True))

# --------------------------------------------
# 5. Amount Distribution
# --------------------------------------------
plt.figure(figsize=(8,4))
sns.histplot(df['Amount'], bins=50, kde=True)
plt.title("Transaction Amount Distribution")
plt.savefig("../outputs/amount_distribution.png")
plt.close()

# --------------------------------------------
# 6. Time Distribution
# --------------------------------------------
plt.figure(figsize=(8,4))
sns.histplot(df['Time'], bins=50)
plt.title("Transaction Time Distribution")
plt.savefig("../outputs/time_distribution.png")
plt.close()

# --------------------------------------------
# 7. Correlation Heatmap
# --------------------------------------------
plt.figure(figsize=(12,8))
corr = df.corr()

sns.heatmap(corr, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap")
plt.savefig("../outputs/heatmap.png")
plt.close()

# --------------------------------------------
# 8. Fraud vs Amount
# --------------------------------------------
plt.figure(figsize=(8,4))
sns.boxplot(x='Class', y='Amount', data=df)
plt.title("Fraud vs Transaction Amount")
plt.savefig("../outputs/fraud_vs_amount.png")
plt.close()

# --------------------------------------------
# 9. Feature Distribution (Optional)
# --------------------------------------------
df.iloc[:, :10].hist(figsize=(12,10))
plt.tight_layout()
plt.savefig("../outputs/feature_distribution.png")
plt.close()

# --------------------------------------------
# 10. Insights
# --------------------------------------------
print("""
================= INSIGHTS =================
1. Dataset is highly imbalanced
2. Fraud transactions are very rare
3. Transaction amounts are skewed
4. Some features show correlation
===========================================
""")

print("EDA Completed Successfully!")