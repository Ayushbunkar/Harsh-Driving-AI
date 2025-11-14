import os
import glob
from typing import List, Tuple, Dict

import pandas as pd
from sklearn.preprocessing import StandardScaler


# Schema definitions (exact headers we will enforce for each type)
RAW14_HEADERS = [
    'sr_no','timestamp','road_type','harsh_event',
    'acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z',
    'mag_x','mag_y','mag_z','event_class'
]

FEATURES61_HEADERS = [
    'Target','AccMeanX','AccMeanY','AccMeanZ','AccCovX','AccCovY','AccCovZ',
    'AccSkewX','AccSkewY','AccSkewZ','AccKurtX','AccKurtY','AccKurtZ',
    'AccSumX','AccSumY','AccSumZ','AccMinX','AccMinY','AccMinZ','AccMaxX',
    'AccMaxY','AccMaxZ','AccVarX','AccVarY','AccVarZ','AccMedianX','AccMedianY',
    'AccMedianZ','AccStdX','AccStdY','AccStdZ','GyroMeanX','GyroMeanY','GyroMeanZ',
    'GyroCovX','GyroCovY','GyroCovZ','GyroSkewX','GyroSkewY','GyroSkewZ','GyroSumX',
    'GyroSumY','GyroSumZ','GyroKurtX','GyroKurtY','GyroKurtZ','GyroMinX','GyroMinY',
    'GyroMinZ','GyroMaxX','GyroMaxY','GyroMaxZ','GyroVarX','GyroVarY','GyroVarZ',
    'GyroMedianX','GyroMedianY','GyroMedianZ','GyroStdX','GyroStdY','GyroStdZ'
]

CLASS12_HEADERS = [
    'Class','DriverID','TaskID','Hour','Minute','Second',
    'GyroX','GyroY','GyroZ','AccX','AccY','AccZ'
]

CLASS8_HEADERS = [
    'AccX','AccY','AccZ','GyroX','GyroY','GyroZ','Class','Timestamp'
]


def load_csv_full(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def detect_schema(cols: List[str]) -> str:
    s = [c.strip() for c in cols]
    if len(s) == 14 and all(c in [h for h in RAW14_HEADERS] for c in s):
        return 'raw14'
    if len(s) == 61 and s[0] == 'Target' and set(s) == set(FEATURES61_HEADERS):
        return 'features61'
    if len(s) == 12 and set(s) == set(CLASS12_HEADERS):
        return 'class12'
    if len(s) == 8 and set(s) == set(CLASS8_HEADERS):
        return 'class8'
    # Heuristics: try to match by subsets
    raw_like = {'sr_no','timestamp','road_type','acc_x','gyro_x','mag_x','event_class'}
    if raw_like.issubset(set(map(str.lower, s))):
        return 'raw14'
    class12_like = {'Class','DriverID','TaskID','GyroX','AccX'}
    if class12_like.issubset(set(s)) and len(s) >= 10:
        return 'class12'
    return 'unknown'


def clean_to_raw14(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower(): c for c in df.columns}
    # Map common variants to target names
    rename_map = {}
    for tgt in RAW14_HEADERS:
        if tgt in df.columns:
            continue
        # if different case present
        if tgt in [c.lower() for c in df.columns]:
            src = lower[tgt]
            rename_map[src] = tgt
    out = df.rename(columns=rename_map)
    # Order and include only expected columns
    out = out[[c for c in RAW14_HEADERS if c in out.columns]]
    # Coerce types where reasonable
    num_cols = ['sr_no','acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z','mag_x','mag_y','mag_z','event_class']
    for c in num_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors='coerce')
    return out


def clean_to_features61(df: pd.DataFrame) -> pd.DataFrame:
    # Keep exactly the defined headers when present, in correct order
    present = [c for c in FEATURES61_HEADERS if c in df.columns]
    out = df[present].copy()
    for c in present:
        out[c] = pd.to_numeric(out[c], errors='coerce') if c != 'Target' else pd.to_numeric(out[c], errors='coerce').astype('Int64')
    return out


def clean_to_class12(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure exactly CLASS12_HEADERS order when available
    present = [c for c in CLASS12_HEADERS if c in df.columns]
    out = df[present].copy()
    # Coerce numeric fields
    for c in ['Hour','Minute','Second','GyroX','GyroY','GyroZ','AccX','AccY','AccZ']:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors='coerce')
    return out


def clean_to_class8(df: pd.DataFrame) -> pd.DataFrame:
    # Reorder to match the expected layout
    present = [c for c in CLASS8_HEADERS if c in df.columns]
    out = df[present].copy()
    for c in ['AccX','AccY','AccZ','GyroX','GyroY','GyroZ','Timestamp']:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors='coerce')
    return out


def numeric_columns(df: pd.DataFrame, exclude: List[str]) -> List[str]:
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def normalize_dataframe(df: pd.DataFrame, label_cols: List[str]) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    cols = numeric_columns(df, exclude=label_cols)
    scaler = StandardScaler()
    df_scaled = df.copy()
    if cols:
        df_scaled[cols] = scaler.fit_transform(df[cols])
    params = {c: (float(scaler.mean_[i]), float(scaler.scale_[i])) for i, c in enumerate(cols)} if cols else {}
    return df_scaled, params


def ensure_dirs(base_models: str):
    for sub in ['cleaned/raw14','cleaned/features61','cleaned/class12','cleaned/class8',
                'merged','normalized']:
        path = os.path.join(base_models, sub)
        os.makedirs(path, exist_ok=True)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.normpath(os.path.join(script_dir, '..', 'data'))
    models_dir = os.path.normpath(os.path.join(script_dir, '..', 'models'))
    ensure_dirs(models_dir)

    print(f"Data directory: {data_dir}")

    csv_paths = sorted(glob.glob(os.path.join(data_dir, 'data*.csv')))

    buckets = {'raw14': [], 'features61': [], 'class12': [], 'class8': [], 'unknown': []}

    for p in csv_paths:
        try:
            df = load_csv_full(p)
        except Exception as e:
            print(f"FAILED to read {os.path.basename(p)}: {e}")
            continue
        schema = detect_schema(list(df.columns))
        out_df = None
        if schema == 'raw14':
            out_df = clean_to_raw14(df)
            out_path = os.path.join(models_dir, 'cleaned', 'raw14', os.path.basename(p))
        elif schema == 'features61':
            out_df = clean_to_features61(df)
            out_path = os.path.join(models_dir, 'cleaned', 'features61', os.path.basename(p))
        elif schema == 'class12':
            out_df = clean_to_class12(df)
            out_path = os.path.join(models_dir, 'cleaned', 'class12', os.path.basename(p))
        elif schema == 'class8':
            out_df = clean_to_class8(df)
            out_path = os.path.join(models_dir, 'cleaned', 'class8', os.path.basename(p))
        else:
            print(f"UNKNOWN schema for {os.path.basename(p)}; skipping standardization")
            buckets['unknown'].append(p)
            continue

        out_df.to_csv(out_path, index=False)
        buckets[schema].append(out_path)
        print(f"Saved cleaned ({schema}): {os.path.basename(out_path)} rows={len(out_df)} cols={out_df.shape[1]}")

    # Merge per schema
    merged_paths = {}
    for schema in ['raw14','features61','class12','class8']:
        files = buckets[schema]
        if not files:
            continue
        dfs = []
        for f in files:
            try:
                dfs.append(pd.read_csv(f))
            except Exception as e:
                print(f"FAILED to load cleaned file {os.path.basename(f)}: {e}")
        if not dfs:
            continue
        merged = pd.concat(dfs, axis=0, ignore_index=True)
        merged_out = os.path.join(models_dir, 'merged', f'{schema}_merged.csv')
        merged.to_csv(merged_out, index=False)
        merged_paths[schema] = merged_out
        print(f"Merged {schema}: rows={len(merged)} -> {merged_out}")

    # Normalize numeric columns per schema (exclude labels)
    label_exclude = {
        'raw14': ['event_class'],
        'features61': ['Target'],
        'class12': ['Class','DriverID','TaskID','Hour','Minute','Second'],
        'class8': ['Class','Timestamp']
    }
    for schema, merged_file in merged_paths.items():
        try:
            dfm = pd.read_csv(merged_file)
        except Exception as e:
            print(f"FAILED to load merged {schema}: {e}")
            continue
        labels = [c for c in label_exclude.get(schema, []) if c in dfm.columns]
        df_norm, params = normalize_dataframe(dfm, label_cols=labels)
        norm_out = os.path.join(models_dir, 'normalized', f'{schema}_normalized.csv')
        df_norm.to_csv(norm_out, index=False)
        print(f"Normalized {schema}: rows={len(df_norm)} -> {norm_out} (cols scaled={len(params)})")

    if buckets['unknown']:
        print("\nFiles with unknown schema (not processed):")
        for p in buckets['unknown']:
            print(f" - {os.path.basename(p)}")


if __name__ == '__main__':
    main()
