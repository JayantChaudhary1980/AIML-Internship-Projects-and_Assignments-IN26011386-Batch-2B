"""
Face Recognition using CNN — Labeled Faces in the Wild (LFW)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings("ignore")
os.makedirs("output", exist_ok=True)

# TASK 1: Load Dataset
print("\n")
print("TASK 1: LOADING LFW DATASET")
print("\n")

# min_faces_per_person=70 keeps only people with enough samples
lfw = fetch_lfw_people(
    min_faces_per_person=70,
    resize=0.5,
    data_home="dataset/",
    download_if_missing=True,
)

X = lfw.images          # shape: (n_samples, h, w)
y = lfw.target
target_names = lfw.target_names
n_classes    = len(target_names)

print(f"Dataset shape: {X.shape}")
print(f"Number of classes: {n_classes}")
print(f"People: {list(target_names)}")
print(f"Class distribution:")
for i, name in enumerate(target_names):
    print(f"  {name}: {np.sum(y == i)}")

# TASK 2: Preprocessing
print("\n" + "\n")
print("TASK 2: PREPROCESSING")
print("\n")

h, w = X.shape[1], X.shape[2]

# Normalize and add channel dimension (grayscale → 3-channel for CNN)
X_norm = X / 255.0
X_rgb  = np.stack([X_norm, X_norm, X_norm], axis=-1)   # (n, h, w, 3)

print(f"Input shape per sample: {X_rgb.shape[1:]}")

X_train, X_test, y_train, y_test = train_test_split(
    X_rgb, y, test_size=0.2, random_state=42, stratify=y
)

y_train_cat = to_categorical(y_train, n_classes)
y_test_cat  = to_categorical(y_test,  n_classes)

print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# TASK 3: Build CNN Model
print("\n" + "\n")
print("TASK 3: BUILDING CNN MODEL")
print("\n")

input_shape = X_rgb.shape[1:]

def build_model(input_shape, n_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), padding="same", activation="relu", input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(n_classes, activation="softmax"),
    ])
    return model

model = build_model(input_shape, n_classes)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# TASK 4: Train
print("\n" + "\n")
print("TASK 4: TRAINING")
print("\n")

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, verbose=1),
]

history = model.fit(
    X_train, y_train_cat,
    epochs=80,
    batch_size=32,
    validation_data=(X_test, y_test_cat),
    callbacks=callbacks,
    verbose=1,
)

# TASK 5: Evaluate
print("\n" + "\n")
print("TASK 5: EVALUATION")
print("\n")

y_pred_prob = model.predict(X_test)
y_pred      = np.argmax(y_pred_prob, axis=1)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted")
rec  = recall_score(y_test, y_pred, average="weighted")
f1   = f1_score(y_test, y_pred, average="weighted")

print(f"\nAccuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=target_names)}")

# Save metrics
metrics_df = pd.DataFrame([{
    "Accuracy": round(acc, 4), "Precision": round(prec, 4),
    "Recall": round(rec, 4),   "F1 Score": round(f1, 4)
}])
metrics_df.to_csv("output/metrics.csv", index=False)

# Training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(history.history["accuracy"],     label="Train")
ax1.plot(history.history["val_accuracy"], label="Val")
ax1.set_title("Accuracy"); ax1.legend()

ax2.plot(history.history["loss"],     label="Train")
ax2.plot(history.history["val_loss"], label="Val")
ax2.set_title("Loss"); ax2.legend()

plt.suptitle("LFW Face Recognition — Training History", fontweight="bold")
plt.tight_layout()
plt.savefig("output/training_history.png", dpi=150)
plt.close()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=target_names, yticklabels=target_names)
plt.title("Confusion Matrix — Face Recognition", fontsize=13, fontweight="bold")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("output/confusion_matrix.png", dpi=150)
plt.close()

print("\nAll outputs saved to output/")
print("Done!")