import os
import numpy as np
import joblib
import tensorflow as tf

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'artifacts', 'raw14_standard_scaler.pkl')
BEST_CKPT = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'best_raw14_lstm.keras')
FINAL_H5 = os.path.join(PROJECT_ROOT, 'models', 'rash_lstm.h5')

FEATURES = ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z','mag_x','mag_y','mag_z']
FS = 20
WIN_S = 5.0


def main():
    if not os.path.exists(SCALER_PATH):
        raise SystemExit('Scaler missing. Train first.')
    model_path = BEST_CKPT if os.path.exists(BEST_CKPT) else FINAL_H5
    if not os.path.exists(model_path):
        raise SystemExit('Model missing. Train first.')

    # Example synthetic reading (you can edit these values)
    # Format per row: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, mag_x, mag_y, mag_z]
    base = np.array([0.0, 0.1, 1.0, 0.01, 0.02, 0.03, 30.0, 5.0, -12.0], dtype=np.float32)

    timesteps = int(FS * WIN_S)  # 100
    # Build a window: add small noise
    rng = np.random.default_rng(123)
    window = np.tile(base, (timesteps, 1)) + rng.normal(0, 0.01, size=(timesteps, len(base)))

    # Scale
    scaler = joblib.load(SCALER_PATH)
    window = scaler.transform(window)

    x = np.expand_dims(window.astype(np.float32), 0)  # (1, T, F)
    model = tf.keras.models.load_model(model_path)
    prob = float(model.predict(x, verbose=0)[0][0])
    label = 'RASH' if prob >= 0.5 else 'SAFE'
    print({'prob': prob, 'label': label})


if __name__ == '__main__':
    main()
