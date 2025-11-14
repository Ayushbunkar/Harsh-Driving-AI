import os
import tensorflow as tf

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
H5_PATH = os.path.join(MODELS_DIR, 'rash_lstm.h5')
SAVED_DIR = os.path.join(MODELS_DIR, 'saved_model', 'rash_lstm')
TFLITE_OUT = os.path.join(MODELS_DIR, 'rash_lstm.tflite')


def main():
    if not os.path.exists(H5_PATH):
        raise SystemExit(f"Model not found: {H5_PATH}. Please train first.")

    # Export SavedModel (if not present)
    if not os.path.exists(SAVED_DIR):
        os.makedirs(os.path.dirname(SAVED_DIR), exist_ok=True)
        model = tf.keras.models.load_model(H5_PATH)
        # Keras 3 provides .export to SavedModel
        model.export(SAVED_DIR)
        print('Exported SavedModel ->', SAVED_DIR)
    else:
        print('Using existing SavedModel ->', SAVED_DIR)

    # TFLite conversion with Select TF Ops and TensorList lowering disabled
    converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_DIR)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter._experimental_lower_tensor_list_ops = False
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()
    with open(TFLITE_OUT, 'wb') as f:
        f.write(tflite_model)

    print('Saved TFLite ->', TFLITE_OUT)


if __name__ == '__main__':
    main()
