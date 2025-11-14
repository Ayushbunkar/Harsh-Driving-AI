import os
import numpy as np
import pandas as pd
import joblib
from typing import Tuple

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf


PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
DATA_MERGED = os.path.join(PROJECT_ROOT, 'models', 'merged', 'raw14_merged.csv')
SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'artifacts', 'raw14_standard_scaler.pkl')
BEST_CKPT = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'best_raw14_lstm.keras')
FINAL_H5 = os.path.join(PROJECT_ROOT, 'models', 'rash_lstm.h5')

FEATURES = ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z','mag_x','mag_y','mag_z']
LABEL_COL = 'event_class'
FS = 20
WIN_S = 5
STEP_S = 2.5


def build_windows(X: np.ndarray, y: np.ndarray, fs: int, win_s: float, step_s: float) -> Tuple[np.ndarray, np.ndarray]:
    win = int(fs * win_s)
    step = int(fs * step_s)
    xs, ys = [], []
    for start in range(0, len(X) - win + 1, step):
        seg = X[start:start+win]
        lab = y[start:start+win]
        label = 1 if np.mean(lab) >= 0.5 else 0
        xs.append(seg)
        ys.append(label)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)


def main():
    if not os.path.exists(DATA_MERGED):
        raise SystemExit('Merged dataset missing. Run code/train.py first.')
    if not os.path.exists(SCALER_PATH):
        raise SystemExit('Scaler missing. Train the model first (code/train_lstm.py).')

    # Prefer best checkpoint if exists, else final h5
    model_path = BEST_CKPT if os.path.exists(BEST_CKPT) else FINAL_H5
    if not os.path.exists(model_path):
        raise SystemExit('Model file not found. Train first.')

    df = pd.read_csv(DATA_MERGED)
    feats = [c for c in FEATURES if c in df.columns]
    if not feats:
        raise SystemExit('Expected feature columns not found in merged dataset')
    for c in feats:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    X = df[feats].values.astype(np.float32)
    y = pd.to_numeric(df.get(LABEL_COL, 0), errors='coerce').fillna(0).astype(int)
    y = (y > 0).astype(int).values

    # Fill + scale
    for i in range(len(feats)):
        col = pd.Series(X[:, i])
        col = col.ffill().bfill().fillna(0.0)
        X[:, i] = col.values
    scaler = joblib.load(SCALER_PATH)
    X = scaler.transform(X)

    Xw, yw = build_windows(X, y, FS, WIN_S, STEP_S)
    if len(Xw) == 0:
        raise SystemExit('No windows produced for evaluation')

    # Use fixed split so results are comparable
    X_train, X_test, y_train, y_test = train_test_split(
        Xw, yw, test_size=0.2, stratify=yw, random_state=42
    )

    model = tf.keras.models.load_model(model_path)
    probs = model.predict(X_test, verbose=0).reshape(-1)
    preds = (probs > 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    print({'model': os.path.basename(model_path), 'windows_test': int(len(y_test)), 'accuracy': float(acc)})
    print('Confusion matrix:\n', confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds))


if __name__ == '__main__':
    main()
