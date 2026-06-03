"""FAZ 2 — Transition matrix (olasılıksal otomata çekirdeği).

- Manuel hesaplanan transition probability ile eşleşme.
- Laplace smoothing (`α=1.0`) → sıfır olasılık yok.
- Her state'in çıkış olasılıkları toplamı = 1.0.
- Sparse dict storage → bellek O(gözlenen geçiş), dense matris değil.
- Log-space hesap = log(linear prob) (1e-9 tolerans).
Bkz. docs/kritik-tasarim-kararlari.md (Laplace formülü, sparse + lazy smoothing).
"""
import math

import numpy as np

from src.automata.transition_matrix import TransitionMatrix


def test_manual_transition_probability():
    # a→b→a→b→a : a→b iki kez, b→a iki kez; V={a,b}, α=1
    patterns = ["a", "b", "a", "b", "a"]
    tm = TransitionMatrix(laplace_alpha=1.0).fit(patterns)
    # P(a→b) = (2+1)/(2 + 1*2) = 3/4 ; P(a→a) = (0+1)/4 = 1/4
    assert math.isclose(tm.transition_prob("a", "b"), 0.75, rel_tol=1e-12)
    assert math.isclose(tm.transition_prob("a", "a"), 0.25, rel_tol=1e-12)
    assert math.isclose(tm.transition_prob("b", "a"), 0.75, rel_tol=1e-12)


def test_laplace_smoothing_no_zero_probability():
    patterns = ["a", "b", "a", "b"]
    tm = TransitionMatrix(laplace_alpha=1.0).fit(patterns)
    # Hiç gözlenmemiş geçiş (b→b) bile sıfır değil
    assert tm.transition_prob("b", "b") > 0.0
    for s_from in tm.states:
        for s_to in tm.states:
            assert tm.transition_prob(s_from, s_to) > 0.0


def test_row_sums_to_one():
    patterns = list("abccabacb")
    tm = TransitionMatrix(laplace_alpha=1.0).fit(patterns)
    for s_from in tm.states:
        total = sum(tm.transition_prob(s_from, s_to) for s_to in tm.states)
        assert math.isclose(total, 1.0, abs_tol=1e-9)
    # gözlenmemiş kaynak state için de uniform olarak 1.0'a toplanır
    unseen_total = sum(tm.transition_prob("zzz", s_to) for s_to in tm.states)
    assert math.isclose(unseen_total, 1.0, abs_tol=1e-9)


def test_sparse_dict_storage():
    # V = {a,b,c,d} ama yalnızca 3 farklı geçiş gözlenir → dense 16 değil 3 girdi
    patterns = ["a", "b", "c", "d", "a", "b"]   # a→b(2), b→c, c→d, d→a
    tm = TransitionMatrix(laplace_alpha=1.0).fit(patterns)
    observed = sum(len(tos) for tos in tm.counts.values())
    assert observed == 4                         # a→b, b→c, c→d, d→a
    assert len(tm.states) == 4
    assert observed < len(tm.states) ** 2        # dense matris değil
    # gözlenmemiş geçiş counts içinde fiziksel olarak yok
    assert "d" not in tm.counts.get("a", {})


def test_log_space_matches_linear():
    patterns = list("abcabcaab")
    tm = TransitionMatrix(laplace_alpha=1.0).fit(patterns)
    for s_from in tm.states:
        for s_to in tm.states:
            p = tm.transition_prob(s_from, s_to)
            assert math.isclose(tm.log_transition_prob(s_from, s_to), math.log(p), abs_tol=1e-9)


def test_transitions_do_not_cross_groups():
    # İki ayrı dosya (grup) verilirse sınırda geçiş sayılmaz
    patterns = ["a", "b", "x", "y"]
    groups = ["f1", "f1", "f2", "f2"]
    tm = TransitionMatrix(laplace_alpha=1.0).fit(patterns, groups=groups)
    # b→x (grup sınırı) sayılmamalı
    assert tm.counts.get("b", {}).get("x", 0) == 0
    assert tm.counts["a"]["b"] == 1
    assert tm.counts["x"]["y"] == 1
