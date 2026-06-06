"""Tahmin verilerini dashboard JSON'una export eder.

Cikti: results/prediction_timeline/skab_timeline.json
        results/prediction_timeline/batadal_timeline.json

Her JSON yapisinda:
  dataset, window_start, window_end, sensor_columns,
  timestamps, sensor_values, ground_truth, models
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
OUTPUTS = ROOT / "outputs" / "baseline_sanity"
DATA = ROOT / "data"
OUT_DIR = ROOT / "results" / "prediction_timeline"

# SKAB penceresi: valve1/13.csv anomali 570-968, biz 430-780 alalim
SKAB_FILE = "valve1/13.csv"
SKAB_WIN_START = 430
SKAB_WIN_END = 780

# BATADAL: test bolumunun ilk 450 satiri
BATADAL_WIN = 450


def load_preds(run_dir: Path, source_file: str) -> "pd.DataFrame | None":
    p = run_dir / "predictions.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    subset = df[df["source_file"] == source_file].copy()
    return subset if len(subset) > 0 else None


def export_skab():
    raw = pd.read_csv(DATA / "skab" / "valve1" / "13.csv", sep=";")
    sensor_cols = [c for c in raw.columns
                   if c not in {"datetime", "anomaly", "changepoint"}]

    # global_start: parquet'te bu source_file'in ilk global row_index'i
    ref_df = load_preds(OUTPUTS / "skab_lstm_original_seed42", SKAB_FILE)
    if ref_df is None:
        ref_df = load_preds(OUTPUTS / "skab_automata_original_seed42", SKAB_FILE)
    global_start = int(ref_df["row_index"].min())

    local_start = SKAB_WIN_START
    local_end = SKAB_WIN_END
    window = raw.iloc[local_start:local_end].reset_index(drop=False)
    # global row_index = global_start + local_offset
    global_indices = [global_start + i for i in range(local_start, local_end)]

    ground_truth = window["anomaly"].astype(int).tolist()
    timestamps = window["datetime"].tolist() if "datetime" in window.columns else []
    sensor_values = {col: [round(float(v), 6) for v in window[col]]
                     for col in sensor_cols}

    models = {}
    model_map = {
        "lstm":     "skab_lstm_original_seed42",
        "cnn1d":    "skab_cnn1d_original_seed42",
        "gru":      "skab_gru_original_seed42",
        "automata": "skab_automata_original_seed42",
    }
    for model, run_name in model_map.items():
        df = load_preds(OUTPUTS / run_name, SKAB_FILE)
        if df is None:
            print(f"  [SKIP] {run_name}")
            continue
        df = df.set_index("row_index")
        labels = [int(df.loc[idx, "y_pred"]) if idx in df.index else -1
                  for idx in global_indices]
        models[model] = {"labels": labels, "scenario": "original"}

    out = {
        "dataset": "skab",
        "source_file": SKAB_FILE,
        "window_start": SKAB_WIN_START,
        "window_end": SKAB_WIN_END,
        "sensor_columns": sensor_cols,
        "timestamps": timestamps,
        "sensor_values": sensor_values,
        "ground_truth": ground_truth,
        "models": models,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "skab_timeline.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    n = SKAB_WIN_END - SKAB_WIN_START
    print(f"SKAB export OK -> {out_path} ({n} rows, {len(models)} models)")


def export_batadal():
    raw = pd.read_csv(DATA / "batadal" / "BATADAL_dataset04.csv",
                      skipinitialspace=True)
    raw.columns = raw.columns.str.strip()
    exclude = {"DATETIME", "ATT_FLAG"}
    sensor_cols = [c for c in raw.columns if c not in exclude]

    raw["label"] = (raw["ATT_FLAG"] == 1).astype(int)

    n = len(raw)
    test_start = int(n * 0.8)
    window = raw.iloc[test_start: test_start + BATADAL_WIN].reset_index(drop=False)
    orig_indices = window["index"].tolist()

    ground_truth = window["label"].astype(int).tolist()
    timestamps = window["DATETIME"].tolist() if "DATETIME" in window.columns else []
    sensor_values = {col: [round(float(v), 6) for v in window[col]]
                     for col in sensor_cols if col in window.columns}

    source_file = "BATADAL_dataset04.csv"
    models = {}
    model_map = {
        "lstm":     "batadal_lstm_original_seed42",
        "cnn1d":    "batadal_cnn1d_original_seed42",
        "gru":      "batadal_gru_original_seed42",
        "automata": "batadal_automata_original_seed42",
    }
    for model, run_name in model_map.items():
        p = OUTPUTS / run_name / "predictions.parquet"
        if not p.exists():
            print(f"  [SKIP] {run_name}")
            continue
        df = pd.read_parquet(p).set_index("row_index")
        labels = [int(df.loc[idx, "y_pred"]) if idx in df.index else -1
                  for idx in orig_indices]
        models[model] = {"labels": labels, "scenario": "original"}

    out = {
        "dataset": "batadal",
        "source_file": source_file,
        "window_start": test_start,
        "window_end": test_start + BATADAL_WIN,
        "sensor_columns": sensor_cols,
        "timestamps": timestamps,
        "sensor_values": sensor_values,
        "ground_truth": ground_truth,
        "models": models,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "batadal_timeline.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"BATADAL export OK -> {out_path} ({BATADAL_WIN} rows, {len(models)} models)")


if __name__ == "__main__":
    print("=== SKAB ===")
    try:
        export_skab()
    except Exception as e:
        print(f"SKAB HATA: {e}")

    print("=== BATADAL ===")
    try:
        export_batadal()
    except Exception as e:
        print(f"BATADAL HATA: {e}")
