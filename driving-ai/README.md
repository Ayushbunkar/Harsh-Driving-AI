# Driving AI - Data Prep and LSTM Training

## Flow
- Prepare data (schema cleaning, merging, normalization)
- Train LSTM from merged raw14 data
- Export artifacts (scaler, model, tflite, metadata)

## Prepare Data
From workspace root:

```powershell
# activate venv if not already
.\driving-ai\\venv\\Scripts\\Activate.ps1
python .\driving-ai\code\train.py
```

Outputs:
- Cleaned per schema: `driving-ai/models/cleaned/...`
- Merged per schema: `driving-ai/models/merged/{raw14|features61|class12|class8}_merged.csv`
- Normalized per schema: `driving-ai/models/normalized/...`

## Train LSTM (market-style)
Trains on `models/merged/raw14_merged.csv` with persisted scaler and callbacks.

```powershell
# default ~5 epochs; override with EPOCHS env
$env:EPOCHS = 2
python .\driving-ai\code\train_lstm.py
```

Artifacts:
- Scaler: `driving-ai/models/artifacts/raw14_standard_scaler.pkl`
- Best checkpoint: `driving-ai/models/checkpoints/best_raw14_lstm.keras`
- Final model: `driving-ai/models/rash_lstm.h5`
- TFLite: `driving-ai/models/rash_lstm.tflite`
- Metadata: `driving-ai/models/metadata/raw14_training_config.json`

## Notes
- Features used: `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, mag_x, mag_y, mag_z`
- Label: `event_class` (converted to binary: >0 -> 1)
- Windowing: 5s windows at 20Hz with 2.5s step (overlap)
- Adjust settings in `code/train_lstm.py` config section.

## Monitor Long Training
- Tail latest CSV log:
```powershell
$root = "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai"
$log = Get-ChildItem "$root\models\logs\*\training_log.csv" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content $log.FullName -Wait
```
- TensorBoard:
```powershell
$py = "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\venv\Scripts\python.exe"
& $py -m tensorboard.main --logdir "$root\models\logs" --host 127.0.0.1 --port 6006
```

## Evaluate Best Model
```powershell
$py = "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\venv\Scripts\python.exe"
& $py "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\code\evaluate.py"
```

## TFLite Conversion (LSTM-safe)
We export SavedModel and convert with Select TF Ops and disabled TensorList lowering.
```powershell
$py = "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\venv\Scripts\python.exe"
& $py "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\code\convert_tflite.py"
```
Output: `driving-ai/models/rash_lstm.tflite` (mobile-ready via Select TF Ops)

## One-Command Live Test
- With hardware (20 Hz recommended; use 7 or 9 values per line):
```powershell
$py = "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\venv\Scripts\python.exe"
& $py "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\code\realtime_ai.py" --port COM5 --baud 115200 --hz 20
```
- Without hardware (demo mode):
```powershell
$py = "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\venv\Scripts\python.exe"
& $py "d:\Yash Coding\sih final\Ai model train\LSTM\driving-ai\code\realtime_ai.py" --demo --hz 20
```
Notes:
- If your ESP32 sends only 7 values (AX,AY,AZ,GX,GY,GZ,SPEED), we fill mag_x/y/z with 0 for prediction.
- For best results match training rate (20 Hz). At lower Hz, you’ll need longer time to fill a 5s window.
