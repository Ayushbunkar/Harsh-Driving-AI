import os
import sys
import time
import argparse
import numpy as np
import joblib
import tensorflow as tf

try:
    import serial
except Exception:
    serial = None

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'artifacts', 'raw14_standard_scaler.pkl')
BEST_CKPT = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'best_raw14_lstm.keras')
FINAL_H5 = os.path.join(PROJECT_ROOT, 'models', 'rash_lstm.h5')

# Model expects these 9 features per timestep
FEATURES = ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z','mag_x','mag_y','mag_z']


def load_model_and_scaler():
    if not os.path.exists(SCALER_PATH):
        raise SystemExit('Scaler missing. Train the model first (models/artifacts/raw14_standard_scaler.pkl).')
    model_path = BEST_CKPT if os.path.exists(BEST_CKPT) else FINAL_H5
    if not os.path.exists(model_path):
        raise SystemExit('Model missing. Train the model first (models/rash_lstm.h5).')
    scaler = joblib.load(SCALER_PATH)
    model = tf.keras.models.load_model(model_path)
    return model, scaler


def parse_line_to_features(line: str):
    parts = [p.strip() for p in line.split(',') if p.strip() != '']
    # Accept 7-value lines (AX,AY,AZ,GX,GY,GZ,SPEED) by filling mag_x/y/z with zeros
    if len(parts) == 7:
        try:
            AX, AY, AZ, GX, GY, GZ, SPEED = map(float, parts)
        except Exception:
            return None
        return [AX, AY, AZ, GX, GY, GZ, 0.0, 0.0, 0.0]
    # Accept 9-value lines (acc_x,...,mag_z)
    if len(parts) == 9:
        try:
            vals = list(map(float, parts))
            return vals
        except Exception:
            return None
    return None


def predict_loop_serial(port: str, baud: int, hz: float, threshold: float):
    if serial is None:
        raise SystemExit('pyserial not installed. Run: pip install pyserial')

    model, scaler = load_model_and_scaler()
    win_s, step_s = 5.0, 2.5
    win_len = int(hz * win_s)
    step = int(hz * step_s)
    if win_len <= 0 or step <= 0:
        raise SystemExit('Invalid hz; results in non-positive window/step length')

    print(f'🔵 LIVE AI START | port={port} baud={baud} hz={hz} win={win_len} step={step}')
    print('Expecting CSV lines like: AX,AY,AZ,GX,GY,GZ[,SPEED or plus mag_x,mag_y,mag_z]')
    buffer = []

    while True:
        try:
            with serial.Serial(port, baud, timeout=2) as esp:
                time.sleep(1.5)
                print('Connected. Waiting for data...')
                while True:
                    raw = esp.readline().decode(errors='ignore').strip()
                    if not raw:
                        continue
                    vals = parse_line_to_features(raw)
                    if vals is None:
                        continue
                    buffer.append(vals)
                    # Keep buffer bounded
                    if len(buffer) > win_len + step:
                        buffer = buffer[-(win_len + step):]
                    if len(buffer) >= win_len:
                        window = np.asarray(buffer[-win_len:], dtype=np.float32)
                        window = scaler.transform(window)
                        x = np.expand_dims(window, 0)
                        prob = float(model.predict(x, verbose=0)[0][0])
                        label = '🚨 RASH' if prob >= threshold else '✔ SAFE'
                        print({'prob': round(prob, 3), 'label': label})
                        # slide
                        if len(buffer) > win_len:
                            buffer = buffer[step:]
        except Exception as e:
            print('Serial error/reconnect:', e)
            time.sleep(2.0)
            continue


def predict_loop_demo(hz: float, threshold: float, seed: int = 123):
    model, scaler = load_model_and_scaler()
    win_s, step_s = 5.0, 2.5
    win_len = int(hz * win_s)
    step = int(hz * step_s)
    rng = np.random.default_rng(seed)
    buffer = []
    print(f'🟣 DEMO MODE | hz={hz} win={win_len} step={step}')
    print('Generating synthetic sensor data ... Ctrl+C to stop')
    base = np.array([0.0, 0.1, 1.0, 0.01, 0.02, 0.03, 30.0, 5.0, -12.0], dtype=np.float32)
    interval = 1.0 / max(hz, 1.0)
    while True:
        sample = base + rng.normal(0, 0.02, size=base.shape)
        buffer.append(sample.tolist())
        if len(buffer) > win_len + step:
            buffer = buffer[-(win_len + step):]
        if len(buffer) >= win_len:
            window = np.asarray(buffer[-win_len:], dtype=np.float32)
            window = scaler.transform(window)
            x = np.expand_dims(window, 0)
            prob = float(model.predict(x, verbose=0)[0][0])
            label = '🚨 RASH' if prob >= threshold else '✔ SAFE'
            print({'prob': round(prob, 3), 'label': label})
            if len(buffer) > win_len:
                buffer = buffer[step:]
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default=os.environ.get('COM_PORT', 'COM5'), help='Serial COM port (e.g., COM5)')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--hz', type=float, default=20.0, help='Expected data rate (Hz). Use 20 for best parity with training.')
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--demo', action='store_true', help='Run without hardware using synthetic data')
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args()

    try:
        if args.demo:
            predict_loop_demo(args.hz, args.threshold, args.seed)
        else:
            predict_loop_serial(args.port, args.baud, args.hz, args.threshold)
    except KeyboardInterrupt:
        print('\nStopped.')


if __name__ == '__main__':
    main()
