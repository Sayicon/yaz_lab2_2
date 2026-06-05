"""FAZ 7 — Otomata parametre sweep testleri.

Sweep config'inden window × alphabet kombinasyonları (4×4=16) doğru üretiliyor;
her kombinasyon F1 + otomata istatistikleri (state sayısı, transition density)
raporluyor; seed'ler arası aggregate mean ± std veriyor. Hızlı/deterministik
olsun diye küçük sentetik bir `LoadedDataset` enjekte edilir.
"""
import numpy as np
import pandas as pd
import yaml

from src.data.dataset import LoadedDataset
from src.experiments.param_sweep import aggregate_sweep, run_sweep, sweep_combinations


def _dataset(n=400, n_features=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    y = (rng.random(n) < 0.3).astype(int)
    cols = [f"s{j}" for j in range(n_features)]
    frame = pd.DataFrame(X, columns=cols)
    frame["anomaly"] = y
    frame["source_file"] = np.array(["f0"] * n)
    return LoadedDataset(frame=frame, feature_columns=cols, label_column="anomaly")


def test_sweep_combinations_count_is_sixteen():
    cfg = yaml.safe_load(open("config/experiment/param_sweep.yaml", encoding="utf-8"))
    combos = sweep_combinations(cfg)
    assert len(combos) == 16            # 4 window × 4 alphabet
    assert len(set(combos)) == 16       # benzersiz
    assert (3, 3) in combos and (6, 6) in combos


def test_sweep_runs_and_reports_metrics_and_automata_stats():
    cfg = {"window_sizes": [3, 4], "alphabet_sizes": [3, 4], "sweep_seeds": [42],
           "batadal_split": [0.6, 0.2, 0.2]}
    records = run_sweep(cfg, datasets=["batadal"], dataset_map={"batadal": _dataset()})
    assert len(records) == 4            # 2×2 kombinasyon × 1 seed × 1 veri seti
    for r in records:
        assert {"dataset", "window_size", "alphabet_size", "seed", "f1",
                "state_count", "transition_density"}.issubset(r)
        assert 0.0 <= r["transition_density"] <= 1.0
        assert r["state_count"] >= 1


def test_aggregate_sweep_groups_over_seeds():
    cfg = {"window_sizes": [4], "alphabet_sizes": [3], "sweep_seeds": [42, 123, 2026],
           "batadal_split": [0.6, 0.2, 0.2]}
    records = run_sweep(cfg, datasets=["batadal"], dataset_map={"batadal": _dataset()})
    agg = aggregate_sweep(records)
    assert len(agg) == 1               # tek (dataset, window, alphabet) grubu
    for col in ("f1_mean", "f1_std", "state_count_mean", "transition_density_mean"):
        assert col in agg.columns
