import os
import numpy as np
import pandas as pd
import joblib
from typing import Tuple

import tensorflow as tf


PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
MERGED = os.path.join(PROJECT_ROOT, 'models', 'merged', 'raw14_merged.csv')
SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'artifacts', 'raw14_standard_scaler.pkl')
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'rash_lstm.h5')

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
    if not os.path.exists(MERGED):
        raise SystemExit(f"Merged file not found: {MERGED}")
    if not os.path.exists(SCALER_PATH):
        raise SystemExit(f"Scaler not found: {SCALER_PATH}. Train the model first.")
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"Model not found: {MODEL_PATH}. Train the model first.")

    df = pd.read_csv(MERGED)
    feats = [c for c in FEATURES if c in df.columns]
    if not feats:
        raise SystemExit('Expected feature columns not found in merged dataset')

    # Prepare arrays
    for c in feats:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    X = df[feats].values.astype(np.float32)
    y = pd.to_numeric(df.get(LABEL_COL, 0), errors='coerce').fillna(0).astype(int)
    y = (y > 0).astype(int).values

    # Fill and scale
    for i in range(len(feats)):
        col = pd.Series(X[:, i])
        col = col.fillna(method='ffill').fillna(method='bfill').fillna(0.0)
        X[:, i] = col.values
    scaler = joblib.load(SCALER_PATH)
    X = scaler.transform(X)

    Xw, yw = build_windows(X, y, FS, WIN_S, STEP_S)
    if len(Xw) == 0:
        raise SystemExit('No windows produced for quick check')

    model = tf.keras.models.load_model(MODEL_PATH)

    # Take last 16 windows for a smoke test
    Xs = Xw[-16:]
    ys = yw[-16:]
    probs = model.predict(Xs, verbose=0).reshape(-1)
    preds = (probs > 0.5).astype(int)

    acc = (preds == ys).mean()
    pos_rate = float((preds == 1).mean())
    print({'windows_checked': int(len(ys)), 'accuracy': float(acc), 'positive_rate': pos_rate})
    print('probs_sample:', np.round(probs[:8], 3).tolist())


if __name__ == '__main__':
    main()
