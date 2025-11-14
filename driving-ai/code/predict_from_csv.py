import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'artifacts', 'raw14_standard_scaler.pkl')
BEST_CKPT = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'best_raw14_lstm.keras')
FINAL_H5 = os.path.join(PROJECT_ROOT, 'models', 'rash_lstm.h5')

FEATURES = ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z','mag_x','mag_y','mag_z']
ALT_MAP = {
    'ax': 'acc_x', 'ay': 'acc_y', 'az': 'acc_z',
    'gx': 'gyro_x', 'gy': 'gyro_y', 'gz': 'gyro_z',
    'magx': 'mag_x', 'magy': 'mag_y', 'magz': 'mag_z',
    'mx': 'mag_x', 'my': 'mag_y', 'mz': 'mag_z',
}
FS = 20
WIN_S = 5.0
STEP_S = 2.5


def build_windows(X: np.ndarray, fs: int, win_s: float, step_s: float) -> np.ndarray:
    win = int(fs * win_s)
    step = int(fs * step_s)
    out = []
    for start in range(0, len(X) - win + 1, step):
        out.append(X[start:start+win])
    return np.asarray(out, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='Path to input CSV with sensor columns')
    ap.add_argument('--threshold', type=float, default=0.5, help='Decision threshold (default 0.5)')
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        raise SystemExit(f'CSV not found: {args.csv}')
    if not os.path.exists(SCALER_PATH):
        raise SystemExit('Scaler missing. Train the model first.')

    model_path = BEST_CKPT if os.path.exists(BEST_CKPT) else FINAL_H5
    if not os.path.exists(model_path):
        raise SystemExit('Model missing. Train the model first.')

    df = pd.read_csv(args.csv)
    # Normalize column names and remap alternatives
    cols_lower = {c.lower(): c for c in df.columns}
    rename = {}
    for k, v in ALT_MAP.items():
        if k in cols_lower and v not in df.columns:
            rename[cols_lower[k]] = v
    df = df.rename(columns=rename)

    # Ensure all features exist
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise SystemExit(f'Missing required columns: {missing}')

    # Extract features in order
    X = df[FEATURES].apply(pd.to_numeric, errors='coerce').values.astype(np.float32)
    # Fill gaps
    for i in range(X.shape[1]):
        col = pd.Series(X[:, i])
        col = col.ffill().bfill().fillna(0.0)
        X[:, i] = col.values

    scaler = joblib.load(SCALER_PATH)
    X = scaler.transform(X)

    Xw = build_windows(X, FS, WIN_S, STEP_S)
    if Xw.size == 0:
        raise SystemExit(f'Not enough rows for a {WIN_S}s window at {FS}Hz (need {int(WIN_S*FS)} rows).')

    model = tf.keras.models.load_model(model_path)
    probs = model.predict(Xw, verbose=0).reshape(-1)
    preds = (probs >= args.threshold).astype(int)

    rash_pct = float((preds == 1).mean())
    print({'windows': int(len(preds)), 'rash_percent': rash_pct, 'threshold': args.threshold})
    print('sample_probs:', np.round(probs[:10], 3).tolist())


if __name__ == '__main__':
    main()
