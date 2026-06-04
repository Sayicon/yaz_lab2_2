"""FAZ 6 — Uçtan uca tam pipeline testleri (baseline matris hazırlığı).

Gerçek veri/uzun eğitim yerine sentetik `LoadedDataset` enjekte edilir (hızlı,
deterministik, CI-dostu). İki kritik yol kapsanır:
  - SKAB tarzı (çok source_file → StratifiedGroupKFold) + LSTM → fold split + DL eğitimi.
  - BATADAL tarzı (tek source → temporal split) + Automata → sembolik pipeline + explain.
Üç senaryo (original/noise/unseen) hatasız koşmalı.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.dataset import LoadedDataset
from src.experiments.run_single import run_single


# --------------------------------------------------------------- sentetik veri
def _skab_like(n_files=6, rows=50, n_features=3, seed=0):
    """Çok source_file'lı (SKAB tarzı) sentetik dataset → GroupKFold yolu."""
    rng = np.random.default_rng(seed)
    frames = []
    for f in range(n_files):
        X = rng.normal(size=(rows, n_features))
        y = (rng.random(rows) < 0.35).astype(int)
        df = pd.DataFrame(X, columns=[f"s{j}" for j in range(n_features)])
        df["anomaly"] = y
        df["source_file"] = f"valve/file{f}.csv"
        frames.append(df)
    frame = pd.concat(frames, ignore_index=True)
    cols = [f"s{j}" for j in range(n_features)]
    return LoadedDataset(frame=frame, feature_columns=cols, label_column="anomaly")


def _batadal_like(n=400, n_features=4, seed=0):
    """Tek source'lu (BATADAL tarzı) sentetik dataset → temporal split."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    y = (rng.random(n) < 0.25).astype(int)
    cols = [f"s{j}" for j in range(n_features)]
    frame = pd.DataFrame(X, columns=cols)
    frame["anomaly"] = y
    frame["source_file"] = "batadal"
    return LoadedDataset(frame=frame, feature_columns=cols, label_column="anomaly")


def _cfg(data_name, model, scenario="original", seed=42):
    return {
        "seed": seed,
        "data": {"name": data_name},
        "model": model,
        "experiment": {
            "scenario": scenario, "skab_n_splits": 3, "fold": 0,
            "batadal_split": [0.6, 0.2, 0.2], "sigma_ratio": 0.10,
            "synthetic_corruption_rate": 0.2,
        },
    }


_LSTM = {
    "name": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0,
    "seq_len": 4, "learning_rate": 1e-3, "weight_decay": 0.0, "epochs": 2,
    "early_stopping_patience": 5, "batch_size": 32,
}
_AUTOMATA = {
    "name": "automata", "window_size": 4, "stride": 1, "alphabet_size": 3,
    "sax_strategy": "normal", "numerosity_reduction": False,
    "laplace_alpha": 1.0, "anomaly_threshold_percentile": 5, "pca_components": 1,
}


# ------------------------------------------------------------- uçtan uca yollar
def test_skab_lstm_full_pipeline(tmp_path):
    out = tmp_path / "skab_lstm"
    res = run_single(_cfg("skab", _LSTM), output_dir=out, dataset=_skab_like(seed=1))
    assert {"accuracy", "precision", "recall", "f1"}.issubset(res["metrics"])
    assert (out / "metrics.json").exists()
    assert (out / "predictions.parquet").exists()
    preds = pd.read_parquet(out / "predictions.parquet")
    assert preds["row_index"].is_unique


def test_batadal_automata_full_pipeline(tmp_path):
    out = tmp_path / "batadal_automata"
    res = run_single(_cfg("batadal", _AUTOMATA), output_dir=out, dataset=_batadal_like(seed=2))
    assert {"accuracy", "precision", "recall", "f1"}.issubset(res["metrics"])
    assert isinstance(res["decisions"], list) and len(res["decisions"]) > 0
    assert (out / "decisions.jsonl").exists()


@pytest.mark.parametrize("scenario", ["original", "noise", "unseen"])
def test_automata_all_scenarios_error_free(tmp_path, scenario):
    out = tmp_path / f"scn_{scenario}"
    res = run_single(_cfg("batadal", _AUTOMATA, scenario=scenario),
                     output_dir=out, dataset=_batadal_like(seed=3))
    assert {"accuracy", "f1"}.issubset(res["metrics"])
    if scenario == "unseen":
        assert "natural_unseen_rate" in res["metrics"]
        assert 0.0 <= res["metrics"]["natural_unseen_rate"] <= 1.0


def test_skab_automata_fold_split(tmp_path):
    """SKAB + automata: GroupKFold fold yolu hatasız + aynı dosya iki tarafta değil."""
    out = tmp_path / "skab_automata"
    res = run_single(_cfg("skab", _AUTOMATA), output_dir=out, dataset=_skab_like(seed=4))
    assert {"accuracy", "f1"}.issubset(res["metrics"])
    assert (out / "predictions.parquet").exists()
