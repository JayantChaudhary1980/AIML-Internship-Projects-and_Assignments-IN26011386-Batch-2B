"""
Train Student Pass/Fail model and save it
Run this once: python train.py
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Generate synthetic dataset (5 features)
np.random.seed(42)
n = 1000

study_hours     = np.random.uniform(0, 10, n)
attendance      = np.random.uniform(40, 100, n)
prev_score      = np.random.uniform(30, 100, n)
assignments     = np.random.uniform(0, 10, n)
sleep_hours     = np.random.uniform(3, 10, n)

# Pass logic: weighted combination
score = (
    0.35 * study_hours / 10 +
    0.25 * (attendance - 40) / 60 +
    0.25 * (prev_score - 30) / 70 +
    0.10 * assignments / 10 +
    0.05 * sleep_hours / 10
)
result = (score + np.random.normal(0, 0.05, n) > 0.5).astype(int)

df = pd.DataFrame({
    "study_hours":   np.round(study_hours, 1),
    "attendance":    np.round(attendance, 1),
    "prev_score":    np.round(prev_score, 1),
    "assignments":   np.round(assignments, 1),
    "sleep_hours":   np.round(sleep_hours, 1),
    "result":        result
})

df.to_csv("dataset/students.csv", index=False)
print(f"Dataset saved. Pass: {result.sum()}, Fail: {n - result.sum()}")

X = df.drop("result", axis=1)
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

model = LogisticRegression(random_state=42)
model.fit(X_train_sc, y_train)

y_pred = model.predict(X_test_sc)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved to model/")