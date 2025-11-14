import os
import time
import numpy as np
import joblib
import tensorflow as tf

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'artifacts', 'raw14_standard_scaler.pkl')
BEST_CKPT = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'best_raw14_lstm.keras')
FINAL_H5 = os.path.join(PROJECT_ROOT, 'models', 'rash_lstm.h5')

FS = 20
WIN_S = 5.0
STEP_S = 0.5  # simulate new step every 0.5s


def realistic_sample(rng: np.random.Generator, rash: bool = False) -> np.ndarray:
    # [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, mag_x, mag_y, mag_z]
    base = np.array([0.0, 0.1, 1.0, 0.01, 0.02, 0.03, 30.0, 5.0, -12.0], dtype=np.float32)
    noise = rng.normal(0, 0.03 if rash else 0.01, size=base.shape)
    # For rash, add spikes on accel/gyro
    if rash and rng.random() < 0.3:
        spike = np.zeros_like(base)
        spike[:6] = rng.normal(0.3, 0.15, size=6)
        base = base + spike
    return base + noise


def main():
    if not os.path.exists(SCALER_PATH):
        raise SystemExit('Scaler missing. Train first.')
    model_path = BEST_CKPT if os.path.exists(BEST_CKPT) else FINAL_H5
    if not os.path.exists(model_path):
        raise SystemExit('Model missing. Train first.')

    scaler = joblib.load(SCALER_PATH)
    model = tf.keras.models.load_model(model_path)

    win_len = int(FS * WIN_S)
    step_n = int(FS * STEP_S)
    buffer = []
    rng = np.random.default_rng(7)

    print('Starting real-time simulation... (Ctrl+C to stop)')
    i = 0
    try:
        while True:
            rash = (i // 40) % 2 == 1  # alternate safe/rash every ~2 seconds
            sample = realistic_sample(rng, rash=rash)
            buffer.append(sample.tolist())
            if len(buffer) >= win_len:
                window = np.array(buffer[-win_len:], dtype=np.float32)
                window = scaler.transform(window)
                x = np.expand_dims(window, 0)
                prob = float(model.predict(x, verbose=0)[0][0])
                label = 'RASH' if prob >= 0.5 else 'SAFE'
                print(f'{i:04d} -> prob={prob:.3f} label={label}')
                if len(buffer) > win_len and step_n > 0:
                    buffer = buffer[step_n:]
            i += 1
            time.sleep(1.0 / FS)
    except KeyboardInterrupt:
        print('Stopped.')


if __name__ == '__main__':
    main()
