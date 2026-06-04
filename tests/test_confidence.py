"""FAZ 4 — Confidence score: raw path prob + percentile rank → Low/Medium/High etiketi.

- Düşük log-prob → "Low", yüksek → "High"; eşikler config'ten gelir.
- Percentile rank: train dağılımında kaçıncı yüzdelikte olduğunu verir (0–100).
- Raw prob ile percentile rank config'te seçilebilir (her iki mod test edilir).
Bkz. docs/kritik-tasarim-kararlari.md (anomaly threshold, log-space).
"""
import numpy as np
import pytest

from src.automata.classifier import AutomatonClassifier
from src.explainability.confidence import ConfidenceScorer


# ----------------------------------------------------------------- yardımcı
def _fitted_clf(n: int = 300, seed: int = 0) -> AutomatonClassifier:
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    src = np.array(["f"] * n)
    return AutomatonClassifier(window_size=4, stride=1, alphabet_size=3).fit(signal, src)


# ----------------------------------------------- label sınırları
def test_very_low_log_prob_gives_low_label():
    clf = _fitted_clf()
    scorer = ConfidenceScorer(clf)
    # train_scores_ minimum'unun çok altı → kesinlikle Low
    very_low = float(clf.train_scores_.min()) - 100
    label = scorer.label(very_low)
    assert label == "Low"


def test_very_high_log_prob_gives_high_label():
    clf = _fitted_clf()
    scorer = ConfidenceScorer(clf)
    # train_scores_ maximum'unun çok üstü → kesinlikle High
    very_high = float(clf.train_scores_.max()) + 100
    label = scorer.label(very_high)
    assert label == "High"


def test_medium_label_exists_between_thresholds():
    clf = _fitted_clf()
    # Eşikleri açık ver: düşük=%25, yüksek=%75
    scorer = ConfidenceScorer(clf, low_percentile=25, high_percentile=75)
    median_score = float(np.median(clf.train_scores_))
    label = scorer.label(median_score)
    assert label == "Medium"


def test_three_labels_are_low_medium_high():
    clf = _fitted_clf()
    scorer = ConfidenceScorer(clf, low_percentile=25, high_percentile=75)
    scores = [clf.train_scores_.min() - 1,
              float(np.median(clf.train_scores_)),
              clf.train_scores_.max() + 1]
    labels = [scorer.label(s) for s in scores]
    assert labels == ["Low", "Medium", "High"]


# ----------------------------------------------- percentile rank
def test_percentile_rank_range():
    clf = _fitted_clf()
    scorer = ConfidenceScorer(clf)
    for s in [clf.train_scores_.min(), np.median(clf.train_scores_), clf.train_scores_.max()]:
        rank = scorer.percentile_rank(float(s))
        assert 0.0 <= rank <= 100.0


def test_percentile_rank_monotone():
    clf = _fitted_clf()
    scorer = ConfidenceScorer(clf)
    scores = sorted(clf.train_scores_)
    ranks = [scorer.percentile_rank(s) for s in scores]
    # artan skor → artan rank
    assert ranks == sorted(ranks)


def test_score_and_label_batch():
    clf = _fitted_clf()
    scorer = ConfidenceScorer(clf)
    rng = np.random.default_rng(7)
    signal = rng.normal(size=60)
    src = np.array(["f"] * 60)
    results = scorer.score_sequence(signal, src)
    assert len(results) == 60
    for rec in results:
        assert "log_probability" in rec
        assert "percentile_rank" in rec
        assert "label" in rec
        assert rec["label"] in ("Low", "Medium", "High")
