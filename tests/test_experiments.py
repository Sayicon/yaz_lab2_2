"""FAZ 5 — Deney pipeline (run_single / run_matrix) testleri.

`run_single(cfg, output_dir, dataset)` glue layer'ı uçtan uca koşar: split →
preprocess → train → evaluate → (otomata için) explain → save. Testler hızlı ve
deterministik olsun diye küçük sentetik bir `LoadedDataset` enjekte edilir (gerçek
veri yüklemesi atlanır). Çoğu test CPU-hızlı otomata modelini kullanır; bir DL smoke.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.dataset import LoadedDataset
from src.experiments.run_single import run_single
from src.experiments.run_matrix import run_matrix


def _dataset(n=300, n_features=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    y = (rng.random(n) < 0.3).astype(int)
    cols = [f"s{j}" for j in range(n_features)]
    frame = pd.DataFrame(X, columns=cols)
    frame["anomaly"] = y
    frame["source_file"] = np.array(["f0"] * n)
    return LoadedDataset(frame=frame, feature_columns=cols, label_column="anomaly")


def _cfg(model_name="automata", scenario="original", seed=42):
    model = {
        "automata": {
            "name": "automata", "window_size": 4, "stride": 1, "alphabet_size": 3,
            "sax_strategy": "normal", "numerosity_reduction": False,
            "laplace_alpha": 1.0, "anomaly_threshold_percentile": 5,
        },
        "lstm": {
            "name": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0,
            "seq_len": 4, "learning_rate": 1e-3, "weight_decay": 0.0, "epochs": 2,
            "early_stopping_patience": 5, "batch_size": 32,
        },
    }[model_name]
    return {
        "seed": seed,
        "data": {"name": "batadal"},  # tek dosya → zaman sıralı split
        "model": model,
        "experiment": {
            "scenario": scenario, "skab_n_splits": 3, "fold": 0,
            "batadal_split": [0.6, 0.2, 0.2], "sigma_ratio": 0.10,
            "synthetic_corruption_rate": 0.2,
        },
    }


def test_run_single_returns_metrics_decisions_config(tmp_path):
    out = tmp_path / "run1"
    res = run_single(_cfg("automata"), output_dir=out, dataset=_dataset(seed=1))
    assert {"accuracy", "precision", "recall", "f1"}.issubset(res["metrics"])
    assert isinstance(res["decisions"], list) and len(res["decisions"]) > 0
    assert "config" in res
    assert (out / "metrics.json").exists()
    assert (out / "config.json").exists()
    assert (out / "predictions.parquet").exists()


def test_run_single_reproducible_same_config_seed(tmp_path):
    ds = _dataset(seed=1)
    r1 = run_single(_cfg("automata"), output_dir=tmp_path / "a", dataset=ds)
    r2 = run_single(_cfg("automata"), output_dir=tmp_path / "b", dataset=ds)
    assert r1["metrics"] == r2["metrics"]


def test_run_single_resume_skips_recompute(tmp_path):
    ds = _dataset(seed=1)
    out = tmp_path / "run"
    r1 = run_single(_cfg("automata"), output_dir=out, dataset=ds)
    assert r1.get("resumed") is False
    r2 = run_single(_cfg("automata"), output_dir=out, dataset=ds)
    assert r2.get("resumed") is True              # metrics.json var → yeniden hesaplama yok
    assert r2["metrics"] == r1["metrics"]


def test_predictions_indexed_by_source_file_and_row_index(tmp_path):
    out = tmp_path / "run"
    run_single(_cfg("automata"), output_dir=out, dataset=_dataset(seed=2))
    preds = pd.read_parquet(out / "predictions.parquet")
    for col in ("source_file", "row_index", "y_true", "y_pred"):
        assert col in preds.columns
    assert preds["row_index"].is_unique          # McNemar için sample alignment


def test_run_matrix_creates_one_dir_per_combo(tmp_path):
    ds = _dataset(seed=1)
    results = run_matrix(_cfg("automata"), models=["automata"], seeds=[42, 123],
                         scenarios=["original"], output_root=tmp_path, dataset=ds)
    assert len(results) == 2
    subdirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(subdirs) == 2
    for d in subdirs:
        assert (d / "metrics.json").exists()


def test_run_single_lstm_smoke(tmp_path):
    out = tmp_path / "lstm"
    res = run_single(_cfg("lstm"), output_dir=out, dataset=_dataset(n=200, seed=5))
    assert {"accuracy", "f1"}.issubset(res["metrics"])
    assert (out / "predictions.parquet").exists()
