import os
import tkinter as tk
import numpy as np
import joblib
import tensorflow as tf

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'artifacts', 'raw14_standard_scaler.pkl')
BEST_CKPT = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'best_raw14_lstm.keras')
FINAL_H5 = os.path.join(PROJECT_ROOT, 'models', 'rash_lstm.h5')

FS = 20
WIN_S = 5.0


def build_window(base: np.ndarray, noise: float) -> np.ndarray:
    T = int(FS * WIN_S)
    rng = np.random.default_rng(1234)
    w = np.tile(base, (T, 1)) + rng.normal(0, noise, size=(T, base.size))
    return w.astype(np.float32)


def main():
    if not os.path.exists(SCALER_PATH):
        raise SystemExit('Scaler missing. Train first.')
    model_path = BEST_CKPT if os.path.exists(BEST_CKPT) else FINAL_H5
    if not os.path.exists(model_path):
        raise SystemExit('Model missing. Train first.')

    scaler = joblib.load(SCALER_PATH)
    model = tf.keras.models.load_model(model_path)

    base = np.array([0.0, 0.1, 1.0, 0.01, 0.02, 0.03, 30.0, 5.0, -12.0], dtype=np.float32)

    root = tk.Tk()
    root.title('Driving Behavior Demo')
    root.geometry('360x220')

    lbl = tk.Label(root, text='Press a button to test', font=('Segoe UI', 14))
    lbl.pack(pady=16)

    def predict_label(noise: float, extra_spike: bool):
        x = base.copy()
        if extra_spike:
            x[:6] += np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.3], dtype=np.float32)
        w = build_window(x, noise)
        w = scaler.transform(w)
        X = np.expand_dims(w, 0)
        prob = float(model.predict(X, verbose=0)[0][0])
        label = 'RASH' if prob >= 0.5 else 'SAFE'
        lbl.configure(text=f'{label}  (prob={prob:.3f})', fg=('red' if label=='RASH' else 'green'))

    btn1 = tk.Button(root, text='Test SAFE', width=18, command=lambda: predict_label(0.01, False))
    btn2 = tk.Button(root, text='Test RASH', width=18, command=lambda: predict_label(0.05, True))
    btn1.pack(pady=8)
    btn2.pack(pady=8)

    root.mainloop()


if __name__ == '__main__':
    main()
