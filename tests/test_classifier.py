"""FAZ 2 — Otomata sınıflandırıcı (path probability + anomaly threshold).

- Sequence path probability log-space çarpımla hesaplanır; uzun dizide underflow yok
  (linear çarpım 0'a düşerken log-space sonlu kalır).
- Anomaly threshold = train path-prob dağılımının 5. percentile'ı; config'ten override.
- predict → window-level karar, sample-level'a broadcast (DL ile aynı uzunluk).
Bkz. docs/kritik-tasarim-kararlari.md (granülarite, threshold, log-space).
"""
import math

import numpy as np
import pytest

from src.automata.transition_matrix import TransitionMatrix
from src.automata.classifier import AutomatonClassifier


# --------------------------------------------------------- path probability
def test_path_log_prob_no_underflow_on_long_sequence():
    rng = np.random.default_rng(0)
    # 5 sembol üzerinde ~uniform stream → her geçiş olasılığı ~0.2
    alpha = "abcde"
    patterns = [alpha[i] for i in rng.integers(0, 5, size=5000)]
    tm = TransitionMatrix(laplace_alpha=1.0).fit(patterns)

    seq = [alpha[i] for i in rng.integers(0, 5, size=1000)]  # 1000-step path
    lp = tm.path_log_prob(seq)
    assert np.isfinite(lp) and lp < 0.0

    # Linear-space çarpım underflow ile 0.0'a düşer → log-space zorunluluğunu gösterir
    naive = 1.0
    for a, b in zip(seq, seq[1:]):
        naive *= tm.transition_prob(a, b)
    assert naive == 0.0

    # Log-space toplam = adım adım log olasılıkların toplamı
    manual = sum(tm.log_transition_prob(a, b) for a, b in zip(seq, seq[1:]))
    assert math.isclose(lp, manual, abs_tol=1e-9)


def test_classifier_path_log_prob_delegates_to_matrix():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=300)
    src = np.array(["f"] * 300)
    clf = AutomatonClassifier(window_size=4, stride=1, alphabet_size=3).fit(signal, src)
    states = clf.transition_matrix.states
    seq = [states[i % len(states)] for i in range(50)]
    assert math.isclose(clf.path_log_prob(seq),
                        clf.transition_matrix.path_log_prob(seq), abs_tol=1e-12)


# ------------------------------------------------------------------ threshold
def test_threshold_is_train_fifth_percentile():
    rng = np.random.default_rng(2)
    signal = rng.normal(size=400)
    src = np.array(["f"] * 400)
    clf = AutomatonClassifier(
        window_size=4, stride=1, alphabet_size=3,
        sax_strategy="normal", anomaly_threshold_percentile=5,
    ).fit(signal, src)

    assert clf.train_scores_.ndim == 1 and clf.train_scores_.size > 0
    assert clf.threshold_ == pytest.approx(np.percentile(clf.train_scores_, 5))


def test_threshold_config_override_beats_percentile():
    rng = np.random.default_rng(3)
    signal = rng.normal(size=200)
    src = np.array(["f"] * 200)
    clf = AutomatonClassifier(
        window_size=4, anomaly_threshold_percentile=5, threshold=-3.5,
    ).fit(signal, src)
    assert clf.threshold_ == -3.5


# -------------------------------------------------------------------- predict
def test_predict_returns_sample_level_binary_labels():
    rng = np.random.default_rng(4)
    signal = rng.normal(size=300)
    src = np.array(["f"] * 300)
    clf = AutomatonClassifier(window_size=4, stride=1, alphabet_size=3).fit(signal, src)
    pred = clf.predict(signal, src)
    assert pred.shape == (300,)                       # her sample için tek etiket
    assert set(np.unique(pred)).issubset({0, 1})


def test_predict_respects_source_file_boundary_length():
    rng = np.random.default_rng(5)
    signal = rng.normal(size=120)
    src = np.array(["A"] * 60 + ["B"] * 60)
    clf = AutomatonClassifier(window_size=4, stride=1, alphabet_size=3).fit(signal, src)
    pred = clf.predict(signal, src)
    assert pred.shape == (120,)
    assert set(np.unique(pred)).issubset({0, 1})
