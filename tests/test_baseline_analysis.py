"""FAZ 6 — Baseline analiz katmanı: confusion/PR/ROC + tablo agregasyonu + istatistik.

- plots: confusion_counts doğru tn/fp/fn/tp; PR/ROC dict + figure üretir.
- baseline: run sonuçlarını record'a düzler; baseline_f1 + full_metrics tabloları
  (model × senaryo mean ± std); doğal unseen rate raporu.
- istatistik: model çiftleri Wilcoxon (F1, seed boyunca) + McNemar (prediction-level).
"""
import matplotlib
matplotlib.use("Agg")  # başsız (headless) backend

import numpy as np
import pandas as pd
import pytest

from src.evaluation.plots import (
    confusion_counts,
    plot_confusion_matrix,
    plot_pr_curve,
    plot_roc_curve,
)
from src.experiments.baseline import (
    records_from_matrix_results,
    build_baseline_tables,
    natural_unseen_rate_report,
    model_pair_wilcoxon,
    mcnemar_between_predictions,
)


# ------------------------------------------------------------------ plots
def test_confusion_counts_known_values():
    y_true = [0, 0, 1, 1, 1, 0]
    y_pred = [0, 1, 1, 0, 1, 0]
    c = confusion_counts(y_true, y_pred)
    # tn: y=0,p=0 → idx0,5 =2 ; fp: y=0,p=1 → idx1 =1 ; fn: y=1,p=0 → idx3 =1 ; tp: y=1,p=1 → idx2,4 =2
    assert c == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}


def test_plot_confusion_matrix_saves_file(tmp_path):
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    path = tmp_path / "cm.png"
    fig = plot_confusion_matrix(y_true, y_pred, title="t", save_path=path)
    assert path.exists()
    assert fig is not None


def test_pr_curve_returns_precision_recall_ap(tmp_path):
    rng = np.random.default_rng(0)
    y_true = (rng.random(100) < 0.3).astype(int)
    scores = rng.random(100)
    out = plot_pr_curve(y_true, scores, save_path=tmp_path / "pr.png")
    assert "precision" in out and "recall" in out and "average_precision" in out
    assert 0.0 <= out["average_precision"] <= 1.0
    assert (tmp_path / "pr.png").exists()


def test_roc_curve_returns_auc(tmp_path):
    rng = np.random.default_rng(1)
    y_true = (rng.random(100) < 0.4).astype(int)
    scores = rng.random(100)
    out = plot_roc_curve(y_true, scores, save_path=tmp_path / "roc.png")
    assert "fpr" in out and "tpr" in out and "auc" in out
    assert 0.0 <= out["auc"] <= 1.0
    assert (tmp_path / "roc.png").exists()


def test_roc_auc_perfect_separation():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])  # mükemmel ayrım
    out = plot_roc_curve(y_true, scores)
    assert out["auc"] == pytest.approx(1.0)


# --------------------------------------------------------------- baseline agg
def _fake_results():
    """run_matrix tarzı sonuç listesi (metrics + config)."""
    results = []
    rng = np.random.default_rng(7)
    for model in ["automata", "lstm"]:
        for scenario in ["original", "noise"]:
            for seed in [42, 123, 7]:
                metrics = {
                    "accuracy": float(rng.uniform(0.6, 0.9)),
                    "precision": float(rng.uniform(0.5, 0.9)),
                    "recall": float(rng.uniform(0.5, 0.9)),
                    "f1": float(rng.uniform(0.5, 0.9)),
                }
                cfg = {"seed": seed, "data": {"name": "batadal"},
                       "model": {"name": model}, "experiment": {"scenario": scenario}}
                results.append({"metrics": metrics, "config": cfg, "decisions": []})
    return results


def test_records_from_matrix_results():
    recs = records_from_matrix_results(_fake_results())
    assert len(recs) == 2 * 2 * 3
    r = recs[0]
    for key in ("dataset", "model", "scenario", "seed", "f1", "accuracy"):
        assert key in r


def test_build_baseline_tables_shape():
    recs = records_from_matrix_results(_fake_results())
    f1_df, full_df = build_baseline_tables(recs)
    # model × scenario kombinasyonu = 2 × 2 = 4 satır
    assert len(f1_df) == 4
    assert "f1_mean" in f1_df.columns and "f1_std" in f1_df.columns
    # full tabloda tüm metrikler
    for m in ("accuracy", "precision", "recall", "f1"):
        assert f"{m}_mean" in full_df.columns


def test_natural_unseen_rate_report():
    results = []
    for seed in [1, 2]:
        results.append({
            "metrics": {"accuracy": 0.8, "f1": 0.5, "natural_unseen_rate": 0.1 * seed},
            "config": {"seed": seed, "data": {"name": "skab"},
                       "model": {"name": "automata"}, "experiment": {"scenario": "unseen"}},
            "decisions": [],
        })
    recs = records_from_matrix_results(results)
    rep = natural_unseen_rate_report(recs)
    assert "natural_unseen_rate_mean" in rep.columns
    assert len(rep) >= 1


# ------------------------------------------------------------- istatistik
def test_model_pair_wilcoxon():
    recs = records_from_matrix_results(_fake_results())
    out = model_pair_wilcoxon(recs, metric="f1")
    # automata vs lstm tek çift
    assert len(out) >= 1
    rec = out[0]
    assert "model_a" in rec and "model_b" in rec and "p_value" in rec


def test_mcnemar_between_predictions():
    # iki model aynı (source_file,row_index) üzerinde → hizalanır
    base = pd.DataFrame({
        "source_file": ["f"] * 6,
        "row_index": list(range(6)),
        "y_true": [0, 1, 1, 0, 1, 0],
    })
    pred_a = base.assign(y_pred=[0, 1, 0, 0, 1, 0])
    pred_b = base.assign(y_pred=[0, 0, 1, 0, 1, 1])
    out = mcnemar_between_predictions(pred_a, pred_b)
    assert "p_value" in out and "b" in out and "c" in out
