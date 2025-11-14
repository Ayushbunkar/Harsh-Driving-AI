import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
LOGS_ROOT = os.path.join(PROJECT_ROOT, 'models', 'logs')


def main():
    paths = glob.glob(os.path.join(LOGS_ROOT, '*', 'training_log.csv'))
    if not paths:
        raise SystemExit('No training_log.csv found. Train the model first.')
    latest = max(paths, key=os.path.getmtime)
    df = pd.read_csv(latest)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    if 'loss' in df and 'val_loss' in df:
        ax[0].plot(df['loss'], label='loss')
        ax[0].plot(df['val_loss'], label='val_loss')
        ax[0].set_title('Loss')
        ax[0].legend()
    if 'accuracy' in df and 'val_accuracy' in df:
        ax[1].plot(df['accuracy'], label='accuracy')
        ax[1].plot(df['val_accuracy'], label='val_accuracy')
        ax[1].set_title('Accuracy')
        ax[1].legend()
    fig.suptitle(os.path.dirname(latest))
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
