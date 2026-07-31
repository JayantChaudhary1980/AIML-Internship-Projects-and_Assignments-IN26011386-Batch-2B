"""
Adult Census Income Prediction
Assignment: ML Classification using Adult Census Income Dataset
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")
os.makedirs("output", exist_ok=True)

# TASK 1: Dataset Understanding
print("\n")
print("TASK 1: DATASET UNDERSTANDING")
print("\n")

df = pd.read_csv("dataset/adult.csv")

# Strip whitespace from column names and string values
df.columns = df.columns.str.strip()
df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))

print(f"\nShape: {df.shape}")
print(f"\nColumns:\n{df.columns.tolist()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nTarget distribution:\n{df['income'].value_counts()}")
print(f"\nStatistical Summary:\n{df.describe()}")


# TASK 2: Data Cleaning
print("\n" + "\n")
print("TASK 2: DATA CLEANING")
print("\n")

# Replace '?' with NaN
df.replace("?", np.nan, inplace=True)

print(f"\nMissing values before cleaning:\n{df.isnull().sum()}")

# Fill missing categorical values with mode
for col in df.select_dtypes(include=["object", "str"]).columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)

print(f"\nMissing values after cleaning:\n{df.isnull().sum()}")

# Drop duplicates
before = len(df)
df.drop_duplicates(inplace=True)
print(f"\nDuplicates removed: {before - len(df)}")

# Remove outliers in 'capital-gain' and 'capital-loss' using IQR
for col in ["capital.gain", "capital.loss"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = len(df)
    df = df[(df[col] >= lower) & (df[col] <= upper)]
    print(f"Outliers removed in '{col}': {before - len(df)}")

print(f"\nCleaned dataset shape: {df.shape}")


# TASK 3: Feature Engineering
print("\n" + "\n")
print("TASK 3: FEATURE ENGINEERING")
print("\n")

# Encode target variable
df["income"] = df["income"].apply(lambda x: 1 if ">50K" in str(x) else 0)
print(f"\nTarget encoding: <=50K → 0, >50K → 1")
print(f"Target balance:\n{df['income'].value_counts()}")

# Label encode all categorical columns
le = LabelEncoder()
categorical_cols = df.select_dtypes(include="object").columns.tolist()
print(f"\nEncoding categorical columns: {categorical_cols}")

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Feature / target split
X = df.drop("income", axis=1)
y = df["income"]

print(f"\nFeatures used: {X.columns.tolist()}")
print(f"Feature matrix shape: {X.shape}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")


# TASK 4: Model Building
print("\n" + "\n")
print("TASK 4: MODEL BUILDING")
print("\n")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
    "SVM":                 SVC(kernel="rbf", probability=True, random_state=42),
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)

    results.append({
        "Algorithm": name,
        "Accuracy":  round(acc, 4),
        "Precision": round(prec, 4),
        "Recall":    round(rec, 4),
        "F1 Score":  round(f1, 4),
        "ROC-AUC":   round(auc, 4),
    })

    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {auc:.4f}")


# TASK 5: Performance Evaluation
print("\n" + "\n")
print("TASK 5: PERFORMANCE EVALUATION")
print("\n")

# Save metrics table
metrics_df = pd.DataFrame(results)
metrics_df.to_csv("output/metrics.csv", index=False)
print(f"\nMetrics saved to output/metrics.csv")
print(f"\n{metrics_df.to_string(index=False)}")

# Best model
best = metrics_df.loc[metrics_df["F1 Score"].idxmax()]
print(f"\nBest model by F1 Score: {best['Algorithm']} (F1={best['F1 Score']})")

# Confusion matrices for all models
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, (name, model) in enumerate(models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=axes[i],
        xticklabels=["<=50K", ">50K"],
        yticklabels=["<=50K", ">50K"],
    )
    axes[i].set_title(f"{name}\nAcc={accuracy_score(y_test, y_pred):.3f}", fontsize=12)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")

# Hide unused subplot
axes[-1].set_visible(False)

plt.suptitle("Confusion Matrices — Adult Census Income Dataset", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("output/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("Confusion matrix plot saved to output/confusion_matrix.png")

print("\nDone! All outputs saved to the output/ directory.")