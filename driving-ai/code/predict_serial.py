import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
import serial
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default=os.environ.get('COM_PORT', 'COM3'))
    ap.add_argument('--baud', type=int, default=9600)
    ap.add_argument('--threshold', type=float, default=0.5)
    args = ap.parse_args()

    if not os.path.exists(SCALER_PATH):
        raise SystemExit('Scaler missing. Train first.')
    model_path = BEST_CKPT if os.path.exists(BEST_CKPT) else FINAL_H5
    if not os.path.exists(model_path):
        raise SystemExit('Model missing. Train first.')

    scaler = joblib.load(SCALER_PATH)
    model = tf.keras.models.load_model(model_path)

    win_len = int(FS * WIN_S)
    step = int(FS * STEP_S)
    buffer = []

    print(f'Listening on {args.port} @ {args.baud}... Expect 9 comma-separated values per line for {FEATURES}')
    with serial.Serial(args.port, args.baud, timeout=1) as ser:
        while True:
            line = ser.readline().decode(errors='ignore').strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) != 9:
                # Try to handle key:value pairs like ax:0.1
                vals = []
                try:
                    for p in parts:
                        if ':' in p:
                            _, v = p.split(':', 1)
                            vals.append(float(v))
                    if len(vals) == 9:
                        parts = vals
                    else:
                        continue
                except Exception:
                    continue
            try:
                values = [float(x) for x in parts]
            except Exception:
                continue

            buffer.append(values)
            if len(buffer) >= win_len:
                window = np.array(buffer[-win_len:], dtype=np.float32)
                window = scaler.transform(window)
                x = np.expand_dims(window, 0)
                prob = float(model.predict(x, verbose=0)[0][0])
                label = 'RASH' if prob >= args.threshold else 'SAFE'
                print({'prob': round(prob, 3), 'label': label})
                # Slide by step
                if len(buffer) > win_len:
                    buffer = buffer[step:]


if __name__ == '__main__':
    main()
