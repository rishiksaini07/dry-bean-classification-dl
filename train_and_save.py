# train_and_save.py
# Run this ONCE (locally or in Colab, wherever Dry_Bean_Dataset.csv lives) to produce
# all the files the Streamlit dashboard needs.
#
# IMPORTANT: this script needs tensorflow installed (pip install -r requirements-training.txt).
# The deployed app itself does NOT need tensorflow — we export the trained weights
# to plain numpy arrays so the website only needs numpy/pandas/sklearn.

import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# ---------------------------------------------------------------------------
# 1. Load & clean (same as notebook)
# ---------------------------------------------------------------------------
df = pd.read_csv("Dry_Bean_Dataset.csv")
df = df.drop_duplicates()

# ---------------------------------------------------------------------------
# 2. Save insight data for the dashboard (per-class feature averages, correlation)
# ---------------------------------------------------------------------------
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

class_avg = df.groupby('Class')[numeric_cols].mean().reset_index()
class_avg.to_csv("insight_class_avg.csv", index=False)

class_counts = df['Class'].value_counts().reset_index()
class_counts.columns = ['Class', 'Count']
class_counts.to_csv("insight_class_counts.csv", index=False)

scatter_sample = df[['Area', 'Perimeter', 'Class']].sample(
    n=min(1000, len(df)), random_state=42
)
scatter_sample.to_csv("insight_scatter.csv", index=False)

correlation = df[numeric_cols].corr()
correlation.to_csv("insight_correlation.csv")

# ---------------------------------------------------------------------------
# 3. Features / target (same as notebook — Z_Score column never actually
#    needed as a model feature, so we just never create it)
# ---------------------------------------------------------------------------
X = df.drop(columns=["Class"])
y = df["Class"]

FEATURE_NAMES = list(X.columns)
print("Feature columns:", FEATURE_NAMES)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
CLASS_NAMES = list(label_encoder.classes_)
num_classes = len(CLASS_NAMES)
print("Classes:", CLASS_NAMES)

# ---------------------------------------------------------------------------
# 4. Split & scale
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 5. Build & train the neural network (same architecture as notebook)
# ---------------------------------------------------------------------------
model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)))
model.add(BatchNormalization())
model.add(Dropout(0.2))
model.add(Dense(32, activation='relu'))
model.add(Dense(16, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ---------------------------------------------------------------------------
# 6. Evaluate
# ---------------------------------------------------------------------------
y_pred_probs = model.predict(X_test_scaled)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
accuracy = accuracy_score(y_test, y_pred_classes)
print(f"\nNeural Network Classification Accuracy: {accuracy:.4f}")

# ---------------------------------------------------------------------------
# 7. Export weights to plain numpy so the deployed app needs NO tensorflow.
#    Layer order: Dense(64) -> BN -> Dropout -> Dense(32) -> Dense(16) -> Dense(num_classes, softmax)
#    Dropout is identity at inference time, so it's skipped entirely below.
# ---------------------------------------------------------------------------
W1, b1 = model.layers[0].get_weights()
gamma1, beta1, mean1, var1 = model.layers[1].get_weights()
W2, b2 = model.layers[3].get_weights()
W3, b3 = model.layers[4].get_weights()
W4, b4 = model.layers[5].get_weights()

bn_epsilon = model.layers[1].epsilon

weights = {
    "W1": W1, "b1": b1, "gamma1": gamma1, "beta1": beta1, "mean1": mean1, "var1": var1,
    "W2": W2, "b2": b2,
    "W3": W3, "b3": b3,
    "W4": W4, "b4": b4,
    "bn_epsilon": np.array(bn_epsilon, dtype=np.float32),
}
np.savez("nn_weights.npz", **weights)

# ---------------------------------------------------------------------------
# 8. Save everything else the app needs
# ---------------------------------------------------------------------------
joblib.dump(scaler, "bean_scaler.pkl")
joblib.dump(FEATURE_NAMES, "bean_features.pkl")
joblib.dump(CLASS_NAMES, "bean_classes.pkl")

with open("bean_metrics.json", "w") as f:
    json.dump({"accuracy": float(accuracy)}, f, indent=2)

with open("training_history.json", "w") as f:
    json.dump({
        "accuracy": [float(x) for x in history.history["accuracy"]],
        "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
        "loss": [float(x) for x in history.history["loss"]],
        "val_loss": [float(x) for x in history.history["val_loss"]],
    }, f)

size_mb = os.path.getsize("nn_weights.npz") / (1024 * 1024)
print(f"\nnn_weights.npz size: {size_mb:.3f} MB")
print("\nSaved: nn_weights.npz, bean_scaler.pkl, bean_features.pkl, bean_classes.pkl,")
print("       bean_metrics.json, training_history.json, insight_class_avg.csv,")
print("       insight_class_counts.csv, insight_scatter.csv, insight_correlation.csv")
