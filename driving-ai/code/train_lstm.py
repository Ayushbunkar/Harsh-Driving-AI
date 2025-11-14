import os
import json
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import joblib

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from datetime import datetime


# ===============================
# Config (adjust as needed)
# ===============================
PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
DATA_MERGED = os.path.join(PROJECT_ROOT, 'models', 'merged', 'raw14_merged.csv')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
ARTIFACTS_DIR = os.path.join(MODELS_DIR, 'artifacts')
CHECKPOINTS_DIR = os.path.join(MODELS_DIR, 'checkpoints')
METADATA_DIR = os.path.join(MODELS_DIR, 'metadata')
LOGS_DIR = os.path.join(MODELS_DIR, 'logs')

SEED = 42
TARGET_HZ = 20
WINDOW_SEC = 5
STEP_SEC = 2.5
EPOCHS = int(os.environ.get('EPOCHS', '5'))
BATCH = 64
VAL_SPLIT = 0.1
TEST_SIZE = 0.2

# Features and label
FEATURES = ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z','mag_x','mag_y','mag_z']
LABEL_COL = 'event_class'  # expected in merged raw14 data


def ensure_dirs():
    for d in [MODELS_DIR, ARTIFACTS_DIR, CHECKPOINTS_DIR, METADATA_DIR, LOGS_DIR]:
        os.makedirs(d, exist_ok=True)


def load_raw14_merged(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Merged dataset not found: {path}. Run data preparation first.')
    df = pd.read_csv(path)
    return df


def sanitize_label(df: pd.DataFrame, label_col: str) -> pd.Series:
    if label_col not in df.columns:
        raise ValueError(f'Label column {label_col} not found in dataset')
    y = pd.to_numeric(df[label_col], errors='coerce').fillna(0).astype(int)
    # Convert to binary (market common: non-zero as positive)
    y = (y > 0).astype(int)
    return y


def build_windows(X: np.ndarray, y: np.ndarray, fs: int, win_s: float, step_s: float) -> Tuple[np.ndarray, np.ndarray]:
    win = int(fs * win_s)
    step = int(fs * step_s)
    xs, ys = [], []
    if win <= 0 or step <= 0:
        raise ValueError('Invalid window/step sizes')
    for start in range(0, len(X) - win + 1, step):
        seg = X[start:start+win]
        lab = y[start:start+win]
        # Majority label
        label = 1 if np.mean(lab) >= 0.5 else 0
        xs.append(seg)
        ys.append(label)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)


def build_model(timesteps: int, n_features: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(timesteps, n_features)),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(64),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid'),
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def main():
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    ensure_dirs()

    print('Loading merged dataset:', DATA_MERGED)
    df = load_raw14_merged(DATA_MERGED)

    # Drop rows with all-NaNs, coerce feature dtypes
    df = df.dropna(how='all').reset_index(drop=True)
    for c in FEATURES:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Filter to available features
    feats = [c for c in FEATURES if c in df.columns]
    if not feats:
        raise SystemExit('No expected feature columns found in merged dataset')
    print('Using features:', feats)

    y = sanitize_label(df, LABEL_COL).values
    X = df[feats].values.astype(np.float32)

    # Fill small gaps then scale
    # Note: simple fill with forward/backward fill at tabular level
    for i, c in enumerate(feats):
        col = pd.Series(X[:, i])
        col = col.fillna(method='ffill').fillna(method='bfill').fillna(0.0)
        X[:, i] = col.values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    scaler_path = os.path.join(ARTIFACTS_DIR, 'raw14_standard_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print('Saved scaler ->', scaler_path)

    # Build windows (assumes uniform sampling)
    print('Building windows at', TARGET_HZ, 'Hz ...')
    Xw, yw = build_windows(X, y, TARGET_HZ, WINDOW_SEC, STEP_SEC)
    if len(Xw) == 0:
        raise SystemExit('No windows produced; adjust WINDOW_SEC/STEP_SEC or verify sampling rate')
    print('Windows shape:', Xw.shape, 'Labels:', dict(zip(*np.unique(yw, return_counts=True))))

    X_train, X_test, y_train, y_test = train_test_split(
        Xw, yw, test_size=TEST_SIZE, stratify=yw, random_state=SEED
    )
    print('Train/Test windows:', X_train.shape[0], X_test.shape[0])

    # Class weights
    class_weights = None
    try:
        cw = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weights = {int(i): float(cw[i]) for i in range(len(cw))}
        print('Class weights:', class_weights)
    except Exception as e:
        print('Class weight calc failed:', e)

    # Model
    timesteps = X_train.shape[1]
    n_features = X_train.shape[2]
    model = build_model(timesteps, n_features)
    model.summary()

    # Callbacks
    ckpt_path = os.path.join(CHECKPOINTS_DIR, 'best_raw14_lstm.keras')
    run_dir = os.path.join(LOGS_DIR, datetime.now().strftime('run-%Y%m%d-%H%M%S'))
    os.makedirs(run_dir, exist_ok=True)
    cb = [
        callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        callbacks.TensorBoard(log_dir=run_dir, histogram_freq=1),
        callbacks.CSVLogger(os.path.join(run_dir, 'training_log.csv')),
    ]

    # Train
    print('Training for', EPOCHS, 'epochs ...')
    history = model.fit(
        X_train, y_train,
        validation_split=VAL_SPLIT,
        epochs=EPOCHS,
        batch_size=BATCH,
        class_weight=class_weights,
        callbacks=cb,
        verbose=2
    )

    # Evaluate
    print('Evaluating ...')
    preds = (model.predict(X_test) > 0.5).astype(int).reshape(-1)
    from sklearn.metrics import classification_report, confusion_matrix
    print(classification_report(y_test, preds))
    print('Confusion matrix:\n', confusion_matrix(y_test, preds))

    # Save final model (Keras) and SavedModel for TFLite conversion reliability
    final_h5 = os.path.join(MODELS_DIR, 'rash_lstm.h5')
    model.save(final_h5)
    print('Saved model ->', final_h5)

    saved_model_dir = os.path.join(MODELS_DIR, 'saved_model', 'rash_lstm')
    os.makedirs(os.path.dirname(saved_model_dir), exist_ok=True)
    model.export(saved_model_dir)
    print('Exported SavedModel ->', saved_model_dir)

    meta = {
        'features': feats,
        'label_col': LABEL_COL,
        'target_hz': TARGET_HZ,
        'window_sec': WINDOW_SEC,
        'step_sec': STEP_SEC,
        'epochs': EPOCHS,
        'batch': BATCH,
        'test_size': TEST_SIZE,
        'val_split': VAL_SPLIT,
        'scaler_path': scaler_path,
        'checkpoint': ckpt_path,
        'merged_source': DATA_MERGED,
        'seed': SEED,
        'log_dir': run_dir,
    }
    meta_path = os.path.join(METADATA_DIR, 'raw14_training_config.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print('Saved metadata ->', meta_path)

    # TFLite export using Select TF Ops and disabling TensorList lowering
    try:
        tflite_path = os.path.join(MODELS_DIR, 'rash_lstm.tflite')
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
        converter._experimental_lower_tensor_list_ops = False
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print('Saved TFLite ->', tflite_path)
    except Exception as e:
        print('TFLite conversion with Select TF Ops failed:', e)


if __name__ == '__main__':
    main()
