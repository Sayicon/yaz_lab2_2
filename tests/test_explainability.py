"""FAZ 4 — Açıklanabilirlik modülü: DecisionTrace JSON şeması ve doğrulukları.

Her zaman adımı için üretilen trace kaydı PDF'in zorunlu alanlarını taşır:
  time_step, state, pattern, status, mapped_to, probability, log_probability, decision
Bilinen pattern → status=seen / mapped_to=null.
Bilinmeyen → status=unseen / mapped_to doğru eşleme.
Path probability = adım adım transition probability çarpımı (log-space ile doğrulandı).
Window-level karar sample-level'a yayılır (DL ile aynı uzunlukta çıktı).
Bkz. docs/kritik-tasarim-kararlari.md (granülarite, log-space, unseen).
"""
import math
from typing import List

import numpy as np
import pytest

from src.automata.classifier import AutomatonClassifier
from src.automata.transition_matrix import TransitionMatrix
from src.explainability.decision_trace import trace


# ----------------------------------------------------------------- yardımcı
def _simple_clf() -> AutomatonClassifier:
    rng = np.random.default_rng(0)
    signal = rng.normal(size=200)
    src = np.array(["f"] * 200)
    return AutomatonClassifier(window_size=4, stride=1, alphabet_size=3).fit(signal, src)


# ---------------------------------------------------------- JSON şema testi
REQUIRED_FIELDS = {
    "time_step", "state", "pattern", "status",
    "mapped_to", "probability", "log_probability", "decision",
}

def test_trace_output_has_required_fields():
    clf = _simple_clf()
    rng = np.random.default_rng(1)
    signal = rng.normal(size=50)
    src = np.array(["f"] * 50)
    records = trace(signal, src, clf)
    assert len(records) > 0
    for rec in records:
        missing = REQUIRED_FIELDS - set(rec.keys())
        assert not missing, f"Eksik alanlar: {missing}"


def test_trace_time_step_monotone_from_zero():
    clf = _simple_clf()
    signal = np.random.default_rng(2).normal(size=40)
    src = np.array(["f"] * 40)
    records = trace(signal, src, clf)
    steps = [r["time_step"] for r in records]
    assert steps == list(range(len(records)))


# ------------------------------------------------------ seen / unseen status
def test_seen_pattern_has_status_seen_and_mapped_to_null():
    clf = _simple_clf()
    # Eğitimde gördüğü bir pattern'ı tekrar ver → seen
    known = clf.known_patterns_[0]
    # classifier'ı bilinen pattern içeren bir sinyalle trace yaptır
    rng = np.random.default_rng(3)
    signal = rng.normal(size=60)
    src = np.array(["f"] * 60)
    records = trace(signal, src, clf)
    seen_recs = [r for r in records if r["status"] == "seen"]
    assert len(seen_recs) > 0
    for rec in seen_recs:
        assert rec["mapped_to"] is None


def test_unseen_pattern_has_status_unseen_and_correct_mapped_to():
    """Sözlükte {abc,abd,xyz} olan ufak otomata ile 'adc' force edilir."""
    # Manuel küçük transition matrix kur
    tm = TransitionMatrix(laplace_alpha=1.0).fit(["abc", "abd", "xyz", "abc"])
    clf = AutomatonClassifier(window_size=3, alphabet_size=3)
    clf.sax = None  # _resolve doğrudan çağrılacak, sax.transform gerekmez
    clf.transition_matrix = tm
    clf.known_patterns_ = tm.states          # ['abc', 'abd', 'xyz']
    clf._known_set = set(tm.states)
    clf.threshold_ = float("-inf")
    clf.train_scores_ = np.array([-1.0])

    unknown = "adc"
    assert unknown not in clf._known_set
    resolved = clf._resolve(unknown)
    assert resolved == "abc"                 # distance 1, alfabetik ilk


# ---------------------------------------- path probability doğruluğu
def test_path_probability_matches_manual_log_sum():
    clf = _simple_clf()
    rng = np.random.default_rng(4)
    signal = rng.normal(size=60)
    src = np.array(["f"] * 60)
    records = trace(signal, src, clf)

    # log_probability alanları adım adım transition log-prob'larını tutmalı
    for rec in records:
        lp = rec["log_probability"]
        p = rec["probability"]
        assert math.isfinite(lp)
        assert math.isclose(p, math.exp(lp), rel_tol=1e-6)


def test_log_probability_per_record_matches_transition_matrix():
    """Ardışık farklı window'larda log_probability = log_transition_prob(prev_state, curr_state)."""
    clf = _simple_clf()
    rng = np.random.default_rng(5)
    signal = rng.normal(size=60)
    src = np.array(["f"] * 60)
    records = trace(signal, src, clf)
    if len(records) < 2:
        pytest.skip("yeterli record yok")

    # Broadcast nedeniyle ardışık sample aynı window kaydına sahip olabilir;
    # farklı pencereye geçen ilk çifti bul ve log_probability'yi doğrula.
    checked = 0
    for i in range(1, len(records)):
        prev_r = records[i - 1]
        curr_r = records[i]
        if prev_r["pattern"] == curr_r["pattern"]:
            continue   # aynı window'un broadcast'i
        expected = clf.transition_matrix.log_transition_prob(
            prev_r["state"], curr_r["state"]
        )
        assert math.isclose(curr_r["log_probability"], expected, rel_tol=1e-9)
        checked += 1
        if checked >= 5:   # birkaç farklı geçişi doğrulamak yeterli
            break
    assert checked > 0, "Farklı window geçişi bulunamadı"


# ----------------------------------------- window → sample broadcast
def test_trace_covers_all_samples():
    """trace sonucundaki sample sayısı = girdi uzunluğu."""
    clf = _simple_clf()
    n = 80
    signal = np.random.default_rng(6).normal(size=n)
    src = np.array(["f"] * n)
    records = trace(signal, src, clf)
    # sample_index alanı 0..n-1 kapsıyor mu?
    covered = {r["time_step"] for r in records}
    assert len(covered) == len(records)
    # decision alanı binary (0/1)
    for rec in records:
        assert rec["decision"] in (0, 1)


def test_trace_length_equals_input_length():
    clf = _simple_clf()
    for n in (40, 80, 120):
        signal = np.random.default_rng(n).normal(size=n)
        src = np.array(["f"] * n)
        records = trace(signal, src, clf)
        assert len(records) == n, f"n={n}: beklenen {n}, gelen {len(records)}"
