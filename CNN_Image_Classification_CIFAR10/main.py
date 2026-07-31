"""
Image Classification using CNN — CIFAR-10
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

warnings.filterwarnings("ignore")
os.makedirs("output", exist_ok=True)

# TASK 1: Load & Understand Dataset
print("\n")
print("TASK 1: LOADING CIFAR-10 DATASET")
print("\n")

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
print(f"Classes: {CLASS_NAMES}")

# TASK 2: Preprocessing
print("\n" + "\n")
print("TASK 2: PREPROCESSING")
print("\n")

# Normalize pixel values to [0, 1]
X_train = X_train.astype("float32") / 255.0
X_test  = X_test.astype("float32")  / 255.0

y_train_flat = y_train.flatten()
y_test_flat  = y_test.flatten()

print(f"Pixel range after normalization: [{X_train.min()}, {X_train.max()}]")

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
)
datagen.fit(X_train)

# TASK 3: Build CNN Model
print("\n" + "\n")
print("TASK 3: BUILDING CNN MODEL")
print("\n")

def build_model():
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu", input_shape=(32, 32, 3)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Classifier
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])
    return model

model = build_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# TASK 4: Train Model
print("\n" + "\n")
print("TASK 4: TRAINING")
print("\n")

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
]

EPOCHS = 50
BATCH  = 64

history = model.fit(
    datagen.flow(X_train, y_train_flat, batch_size=BATCH),
    epochs=EPOCHS,
    validation_data=(X_test, y_test_flat),
    callbacks=callbacks,
    verbose=1,
)

# TASK 5: Evaluate & Save Outputs
print("\n" + "\n")
print("TASK 5: EVALUATION")
print("\n")

y_pred_prob = model.predict(X_test)
y_pred      = np.argmax(y_pred_prob, axis=1)

acc  = accuracy_score(y_test_flat, y_pred)
prec = precision_score(y_test_flat, y_pred, average="weighted")
rec  = recall_score(y_test_flat, y_pred, average="weighted")
f1   = f1_score(y_test_flat, y_pred, average="weighted")

print(f"\nAccuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test_flat, y_pred, target_names=CLASS_NAMES)}")

# Save metrics CSV
metrics_df = pd.DataFrame([{
    "Accuracy": round(acc, 4), "Precision": round(prec, 4),
    "Recall": round(rec, 4),   "F1 Score": round(f1, 4)
}])
metrics_df.to_csv("output/metrics.csv", index=False)
print("Metrics saved to output/metrics.csv")

# Training history plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(history.history["accuracy"],     label="Train Accuracy")
ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
ax1.set_title("Accuracy over Epochs")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
ax1.legend()

ax2.plot(history.history["loss"],     label="Train Loss")
ax2.plot(history.history["val_loss"], label="Val Loss")
ax2.set_title("Loss over Epochs")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.legend()

plt.suptitle("CIFAR-10 CNN Training History", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("output/training_history.png", dpi=150)
plt.close()
print("Training history saved to output/training_history.png")

# Confusion matrix
cm = confusion_matrix(y_test_flat, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix — CIFAR-10 CNN", fontsize=14, fontweight="bold")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("output/confusion_matrix.png", dpi=150)
plt.close()
print("Confusion matrix saved to output/confusion_matrix.png")

print("\nDone!")