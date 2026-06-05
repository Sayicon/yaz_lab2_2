"""Otomata parametre duyarlılığı (FAZ 7, Aşama 2).

window ∈ {3,4,5,6} × alphabet ∈ {3,4,5,6} grid'inde otomatayı koşar; her kombinasyon
için F1 (+ accuracy/precision/recall) ve otomata istatistiklerini (state sayısı,
transition density = gözlenen geçiş / |V|²) toplar. SKAB için 3 fold, BATADAL için
tek zaman-sıralı split üzerinde tekrarlanır (orijinal senaryo deterministik).

Veri/split/ön-işleme `run_single` yardımcıları + FAZ 1 sınıfları ile paylaşılır
(kod tekrarı yok). Heatmap üretimi `plot_sweep_heatmap` ile; tablo aggregation
`reporters.aggregate_mean_std` ile. Bkz. docs/deney-matrisi.md (Aşama 2).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.preprocessing import Normalizer, PCAReducer
from src.evaluation.metrics import classification_metrics
from src.evaluation.reporters import aggregate_mean_std
from src.experiments.run_single import _make_split

METRIC_COLS = ("f1", "accuracy", "precision", "recall", "state_count", "transition_density")


def sweep_combinations(sweep_cfg: Mapping) -> List[Tuple[int, int]]:
    """(window_size, alphabet_size) kombinasyonları (kartezyen çarpım)."""
    windows = list(sweep_cfg["window_sizes"])
    alphabets = list(sweep_cfg["alphabet_sizes"])
    return [(int(w), int(a)) for w in windows for a in alphabets]


def automata_stats(clf) -> Dict[str, float]:
    """state sayısı (|V|), gözlenen geçiş ve transition density (gözlenen / |V|²)."""
    tm = clf.transition_matrix
    n_states = len(tm.states)
    observed = int(sum(len(tos) for tos in tm.counts.values()))
    total = n_states * n_states
    density = (observed / total) if total > 0 else 0.0
    return {"state_count": n_states, "observed_transitions": observed,
            "transition_density": float(density)}


def fit_automata_combo(dataset, data_name, window_size, alphabet_size, seed, exp_cfg,
                       base_model_cfg: Optional[Mapping] = None):
    """Bir kombinasyon için otomatayı fit eder. (clf, signal, y, src, train_idx, test_idx) döndürür.

    Veri/split/ön-işleme run_single ile aynı (paylaşılan `_make_split` + Normalizer + PCA→1D).
    Hem metrik hesabı hem de state diagram için (clf'e erişim) ortak kullanılır.
    """
    from src.automata.classifier import AutomatonClassifier

    model_cfg = dict(base_model_cfg or {})
    model_cfg.update({"name": "automata", "window_size": int(window_size),
                      "alphabet_size": int(alphabet_size)})

    frame = dataset.frame.reset_index(drop=True)
    X = frame[dataset.feature_columns].to_numpy(dtype=float)
    y = frame[dataset.label_column].to_numpy(dtype=int)
    src = (frame["source_file"].to_numpy()
           if "source_file" in frame.columns else np.array(["f0"] * len(frame)))

    train_idx, _valid_idx, test_idx = _make_split(data_name, y, src, exp_cfg, seed)
    normalizer = Normalizer().fit(X[train_idx])
    Xn = normalizer.transform(X)
    pca = PCAReducer(n_components=int(model_cfg.get("pca_components", 1))).fit(Xn[train_idx])
    signal = pca.transform(Xn).ravel()

    clf = AutomatonClassifier.from_config(model_cfg).fit(signal[train_idx], src[train_idx])
    return clf, signal, y, src, train_idx, test_idx


def run_param_combo(dataset, data_name, window_size, alphabet_size, seed, exp_cfg,
                    base_model_cfg: Optional[Mapping] = None) -> Dict:
    """Tek (veri, window, alphabet, split) için otomatayı fit/predict eder, record döndürür."""
    clf, signal, y, src, _train_idx, test_idx = fit_automata_combo(
        dataset, data_name, window_size, alphabet_size, seed, exp_cfg, base_model_cfg)
    y_pred = clf.predict(signal[test_idx], src[test_idx])
    metrics = classification_metrics(y[test_idx], y_pred)

    record = {"dataset": data_name, "window_size": int(window_size),
              "alphabet_size": int(alphabet_size), "seed": int(seed)}
    record.update(metrics)
    record.update(automata_stats(clf))
    return record


def run_sweep(sweep_cfg: Mapping, datasets: Sequence[str],
              base_model_cfg: Optional[Mapping] = None,
              dataset_map: Optional[Mapping] = None,
              data_root: str = "data") -> List[Dict]:
    """Tüm window × alphabet × dataset × seed kombinasyonlarını koşar (record listesi).

    SKAB için her seed bir fold'a eşlenir (gerçek varyans); BATADAL için tek zaman
    split (orijinal senaryo deterministik). `dataset_map` verilirse veri yüklemesi atlanır.
    """
    combos = sweep_combinations(sweep_cfg)
    seeds = list(sweep_cfg.get("sweep_seeds", [42, 123, 2026]))
    records: List[Dict] = []

    for data_name in datasets:
        dataset = (dataset_map or {}).get(data_name)
        if dataset is None:
            from src.experiments.run_single import _load_dataset
            import yaml
            data_cfg = yaml.safe_load(
                open(f"config/data/{data_name}.yaml", encoding="utf-8"))
            dataset = _load_dataset({"data": data_cfg, "paths": {"data_root": data_root}})

        for window_size, alphabet_size in combos:
            for i, seed in enumerate(seeds):
                exp_cfg = {
                    "scenario": "original",
                    "batadal_split": sweep_cfg.get("batadal_split", [0.6, 0.2, 0.2]),
                    "skab_n_splits": sweep_cfg.get("skab_n_splits", 5),
                    "fold": i if data_name == "skab" else 0,
                }
                records.append(run_param_combo(
                    dataset, data_name, window_size, alphabet_size, seed,
                    exp_cfg, base_model_cfg))
    return records


def aggregate_sweep(records: Sequence[Dict]) -> pd.DataFrame:
    """(dataset, window_size, alphabet_size) bazında metriklerin mean ± std'si."""
    df = pd.DataFrame(list(records))
    metric_cols = [c for c in METRIC_COLS if c in df.columns]
    return aggregate_mean_std(df, ["dataset", "window_size", "alphabet_size"], metric_cols)


def plot_sweep_heatmap(agg_df: pd.DataFrame, value_col: str, dataset: str,
                       window_sizes: Sequence[int], alphabet_sizes: Sequence[int],
                       save_path: Optional[Path] = None, title: Optional[str] = None,
                       cmap: str = "viridis") -> plt.Figure:
    """window (satır) × alphabet (sütun) heatmap'i; hücrelerde değer yazılı."""
    windows = list(window_sizes)
    alphabets = list(alphabet_sizes)
    sub = agg_df[agg_df["dataset"] == dataset]
    grid = np.full((len(windows), len(alphabets)), np.nan)
    for _, row in sub.iterrows():
        wi = windows.index(int(row["window_size"]))
        ai = alphabets.index(int(row["alphabet_size"]))
        grid[wi, ai] = row[value_col]

    fig, ax = plt.subplots(figsize=(1.4 * len(alphabets) + 1.5, 1.2 * len(windows) + 1.0))
    im = ax.imshow(grid, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(alphabets)))
    ax.set_yticks(range(len(windows)))
    ax.set_xticklabels(alphabets)
    ax.set_yticklabels(windows)
    ax.set_xlabel("alphabet_size")
    ax.set_ylabel("window_size")
    ax.set_title(title or f"{value_col} — {dataset}")
    for wi in range(len(windows)):
        for ai in range(len(alphabets)):
            if not np.isnan(grid[wi, ai]):
                ax.text(ai, wi, f"{grid[wi, ai]:.2f}", ha="center", va="center",
                        color="white" if grid[wi, ai] < np.nanmean(grid) else "black",
                        fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=value_col)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def write_sweep_outputs(records: Sequence[Dict], sweep_cfg: Mapping,
                        tables_dir, figures_dir) -> Dict[str, Path]:
    """param_sweep tablolarını + her veri seti için 3 heatmap'i yazar; yolları döndürür."""
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    agg = aggregate_sweep(records)
    agg.to_csv(tables_dir / "param_sweep_full.csv", index=False)
    f1_cols = ["dataset", "window_size", "alphabet_size", "f1_mean", "f1_std"]
    agg[f1_cols].to_csv(tables_dir / "param_sweep_f1.csv", index=False)

    windows = list(sweep_cfg["window_sizes"])
    alphabets = list(sweep_cfg["alphabet_sizes"])
    paths: Dict[str, Path] = {"param_sweep_full": tables_dir / "param_sweep_full.csv"}
    metric_titles = {"f1_mean": "F1", "state_count_mean": "state count",
                     "transition_density_mean": "transition density"}
    for dataset in sorted(agg["dataset"].unique()):
        for col, label in metric_titles.items():
            if col not in agg.columns:
                continue
            key = f"sweep_{col.replace('_mean', '')}_{dataset}"
            path = figures_dir / f"{key}.png"
            plot_sweep_heatmap(agg, col, dataset, windows, alphabets,
                               save_path=path, title=f"{label} (window × alphabet) — {dataset}")
            paths[key] = path
    return paths
