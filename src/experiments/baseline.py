"""Baseline analiz sürücüsü (FAZ 6 — Kerem analiz).

`run_matrix` çıktısını (veya benzer sonuç listesini) alıp:
  - record'lara düzler (`records_from_matrix_results`),
  - baseline tabloları üretir (`build_baseline_tables` → f1 + full metrics, mean ± std),
  - doğal unseen rate raporu çıkarır (`natural_unseen_rate_report`),
  - model çiftleri arası Wilcoxon (`model_pair_wilcoxon`) ve prediction-level McNemar
    (`mcnemar_between_predictions`) hesaplar.
Tablo/figür yazımı `reporters` + `plots` modüllerine delege edilir.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.evaluation.reporters import aggregate_mean_std, save_table_csv
from src.evaluation.statistical_tests import mcnemar_test, wilcoxon_test

METRIC_COLS = ("accuracy", "precision", "recall", "f1")


def records_from_matrix_results(results: Sequence[dict]) -> List[dict]:
    """run_matrix sonuçlarını düz record listesine çevirir (config + metrics birleşir)."""
    records: List[dict] = []
    for res in results:
        cfg = res.get("config", {})
        metrics = res.get("metrics", {})
        rec = {
            "dataset": cfg.get("data", {}).get("name", "?"),
            "model": cfg.get("model", {}).get("name", "?"),
            "scenario": cfg.get("experiment", {}).get("scenario", "original"),
            "seed": cfg.get("seed"),
        }
        rec.update({k: metrics.get(k) for k in METRIC_COLS})
        if "natural_unseen_rate" in metrics:
            rec["natural_unseen_rate"] = metrics["natural_unseen_rate"]
        records.append(rec)
    return records


def build_baseline_tables(records: Sequence[dict]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(f1_table, full_metrics_table) — model × senaryo × dataset mean ± std."""
    df = pd.DataFrame(list(records))
    group_cols = [c for c in ("dataset", "model", "scenario") if c in df.columns]
    full_df = aggregate_mean_std(df, group_cols, list(METRIC_COLS))
    f1_cols = group_cols + ["f1_mean", "f1_std"]
    f1_df = full_df[f1_cols].copy()
    return f1_df, full_df


def natural_unseen_rate_report(records: Sequence[dict]) -> pd.DataFrame:
    """unseen senaryosundaki doğal unseen oranını dataset × model bazında özetler."""
    df = pd.DataFrame(list(records))
    if "natural_unseen_rate" not in df.columns:
        return pd.DataFrame(columns=["dataset", "model", "natural_unseen_rate_mean"])
    sub = df[df["natural_unseen_rate"].notna()]
    group_cols = [c for c in ("dataset", "model", "scenario") if c in sub.columns]
    return aggregate_mean_std(sub, group_cols, ["natural_unseen_rate"])


def model_pair_wilcoxon(records: Sequence[dict], metric: str = "f1") -> List[Dict]:
    """Aynı (dataset, scenario, seed) hizasında model çiftleri için paired Wilcoxon."""
    df = pd.DataFrame(list(records))
    out: List[Dict] = []
    for dataset in sorted(df["dataset"].dropna().unique()):
        for scenario in sorted(df["scenario"].dropna().unique()):
            sub = df[(df["dataset"] == dataset) & (df["scenario"] == scenario)]
            models = sorted(sub["model"].dropna().unique())
            for a, b in combinations(models, 2):
                xa = sub[sub["model"] == a].sort_values("seed")[metric].to_numpy(dtype=float)
                xb = sub[sub["model"] == b].sort_values("seed")[metric].to_numpy(dtype=float)
                if len(xa) != len(xb) or len(xa) < 1 or np.allclose(xa, xb):
                    p, stat = 1.0, 0.0  # fark yok / hizalanamaz → anlamlı değil
                else:
                    try:
                        res = wilcoxon_test(xa, xb)
                        p, stat = res["p_value"], res["statistic"]
                    except ValueError:
                        p, stat = 1.0, 0.0
                out.append({
                    "dataset": dataset, "scenario": scenario,
                    "model_a": a, "model_b": b, "metric": metric,
                    "statistic": stat, "p_value": p, "n": len(xa),
                })
    return out


def mcnemar_between_predictions(pred_a: pd.DataFrame, pred_b: pd.DataFrame,
                                *, exact: bool = True) -> Dict:
    """İki modelin (source_file,row_index)-hizalı prediction'ları üzerinde McNemar."""
    keys = ["source_file", "row_index"]
    merged = pred_a.merge(pred_b, on=keys, suffixes=("_a", "_b"))
    y_true = merged["y_true_a"].to_numpy()
    pa = merged["y_pred_a"].to_numpy()
    pb = merged["y_pred_b"].to_numpy()

    correct_a = pa == y_true
    correct_b = pb == y_true
    n00 = int(np.sum(~correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))   # a yanlış, b doğru
    n10 = int(np.sum(correct_a & ~correct_b))   # a doğru, b yanlış
    n11 = int(np.sum(correct_a & correct_b))
    return mcnemar_test([[n00, n01], [n10, n11]], exact=exact)


def write_baseline_outputs(records: Sequence[dict], tables_dir) -> Dict[str, Path]:
    """baseline_f1.csv + baseline_full_metrics.csv yazar, yolları döndürür."""
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    f1_df, full_df = build_baseline_tables(records)
    f1_path = tables_dir / "baseline_f1.csv"
    full_path = tables_dir / "baseline_full_metrics.csv"
    save_table_csv(f1_df, f1_path)
    save_table_csv(full_df, full_path)
    return {"baseline_f1": f1_path, "baseline_full_metrics": full_path}
