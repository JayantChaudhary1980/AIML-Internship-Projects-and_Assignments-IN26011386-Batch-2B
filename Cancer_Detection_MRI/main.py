"""
Cancer Detection using CNN — Brain MRI Image Classification
Dataset: Brain Tumor MRI Dataset (Kaggle)
Classes: glioma, meningioma, notumor, pituitary
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

warnings.filterwarnings("ignore")
os.makedirs("output", exist_ok=True)

# CONFIG
IMG_SIZE   = (150, 150)
BATCH_SIZE = 32
EPOCHS     = 50
DATASET_DIR = "dataset"  

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# TASK 1: Load & Understand Dataset
print("\n")
print("TASK 1: LOADING DATASET")
print("\n")

train_dir = os.path.join(DATASET_DIR, "Training")
test_dir  = os.path.join(DATASET_DIR, "Testing")

# Count images per class
for split, path in [("Training", train_dir), ("Testing", test_dir)]:
    print(f"\n{split} set:")
    for cls in CLASS_NAMES:
        cls_path = os.path.join(path, cls)
        if os.path.exists(cls_path):
            count = len(os.listdir(cls_path))
            print(f"  {cls}: {count} images")

# TASK 2: Preprocessing & Augmentation
print("\n" + "\n")
print("TASK 2: PREPROCESSING & AUGMENTATION")
print("\n")

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest",
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    shuffle=True,
)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    shuffle=False,
)

print(f"\nClass indices: {train_gen.class_indices}")
print(f"Train batches: {len(train_gen)}, Test batches: {len(test_gen)}")

# TASK 3: Build CNN Model
print("\n" + "\n")
print("TASK 3: BUILDING CNN MODEL")
print("\n")

def build_model(input_shape=(150, 150, 3), n_classes=4):
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu", input_shape=input_shape),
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
        layers.Dropout(0.3),

        # Block 4
        layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(n_classes, activation="softmax"),
    ])
    return model

model = build_model()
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
    EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
]

history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=test_gen,
    callbacks=callbacks,
    verbose=1,
)

# TASK 5: Evaluate
print("\n" + "\n")
print("TASK 5: EVALUATION")
print("\n")

test_gen.reset()
y_pred_prob = model.predict(test_gen, verbose=0)
y_pred      = np.argmax(y_pred_prob, axis=1)
y_true      = test_gen.classes

acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted")
rec  = recall_score(y_true, y_pred, average="weighted")
f1   = f1_score(y_true, y_pred, average="weighted")

print(f"\nAccuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"\nClassification Report:\n{classification_report(y_true, y_pred, target_names=CLASS_NAMES)}")

# Save metrics
metrics_df = pd.DataFrame([{
    "Accuracy": round(acc, 4), "Precision": round(prec, 4),
    "Recall": round(rec, 4),   "F1 Score": round(f1, 4)
}])
metrics_df.to_csv("output/metrics.csv", index=False)
print("Metrics saved to output/metrics.csv")

# Training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(history.history["accuracy"],     label="Train")
ax1.plot(history.history["val_accuracy"], label="Val")
ax1.set_title("Accuracy over Epochs"); ax1.legend()

ax2.plot(history.history["loss"],     label="Train")
ax2.plot(history.history["val_loss"], label="Val")
ax2.set_title("Loss over Epochs"); ax2.legend()

plt.suptitle("Cancer Detection CNN — Training History", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("output/training_history.png", dpi=150)
plt.close()
print("Training history saved.")

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix — Cancer Detection MRI", fontsize=13, fontweight="bold")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("output/confusion_matrix.png", dpi=150)
plt.close()
print("Confusion matrix saved.")

print("\nAll outputs saved to output/")
print("Done!")