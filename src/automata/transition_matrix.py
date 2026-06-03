"""Olasılıksal otomata transition matrix — sparse dict + Laplace smoothing.

`counts`: `{from_state: {to_state: count}}` — yalnızca gözlenen geçişler tutulur,
yani bellek O(gözlenen geçiş) (dense |V|² matris değil). Olasılık lazy hesaplanır:

    P(s_i → s_j) = (count + α) / (total_i + α · |V|)

burada `|V|` gözlenen state sayısı (vocabulary). Laplace smoothing (`α=1.0` default)
sıfır olasılığı engeller; her satır (bir state'ten çıkış olasılıkları) toplamı 1.0'dır.
Log-space yardımcıları uzun dizilerde underflow'u önler.
Bkz. docs/kritik-tasarim-kararlari.md (Laplace formülü, sparse + lazy, log-space).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np


class TransitionMatrix:
    def __init__(self, laplace_alpha: float = 1.0) -> None:
        self.laplace_alpha = float(laplace_alpha)
        self._counts: Dict[str, Dict[str, int]] = {}
        self._totals: Dict[str, int] = {}
        self._states: List[str] = []

    def fit(self, patterns: Sequence[str], groups: Optional[Sequence] = None) -> "TransitionMatrix":
        """Ardışık pattern çiftlerinden geçiş sayımlarını kurar.

        `groups` verilirse (ör. source_file), grup değişen sınırda geçiş sayılmaz.
        """
        patterns = list(patterns)
        groups = list(groups) if groups is not None else None

        counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        totals: Dict[str, int] = defaultdict(int)
        states = set()

        for i, p in enumerate(patterns):
            states.add(p)
            if i == 0:
                continue
            if groups is not None and groups[i] != groups[i - 1]:
                continue  # source_file sınırı → yapay geçiş yok
            a, b = patterns[i - 1], patterns[i]
            counts[a][b] += 1
            totals[a] += 1

        self._counts = {a: dict(tos) for a, tos in counts.items()}
        self._totals = dict(totals)
        self._states = sorted(states)
        return self

    # -------------------------------------------------------------- erişim
    @property
    def states(self) -> List[str]:
        return list(self._states)

    @property
    def counts(self) -> Dict[str, Dict[str, int]]:
        """Sparse geçiş sayımları (yalnızca gözlenen from→to girdileri)."""
        return self._counts

    def _denominator(self, from_state: str) -> float:
        return self._totals.get(from_state, 0) + self.laplace_alpha * len(self._states)

    # -------------------------------------------------------------- olasılık
    def transition_prob(self, from_state: str, to_state: str) -> float:
        count = self._counts.get(from_state, {}).get(to_state, 0)
        return (count + self.laplace_alpha) / self._denominator(from_state)

    def log_transition_prob(self, from_state: str, to_state: str) -> float:
        count = self._counts.get(from_state, {}).get(to_state, 0)
        return math.log(count + self.laplace_alpha) - math.log(self._denominator(from_state))

    def path_log_prob(self, sequence: Sequence[str]) -> float:
        """Bir state dizisinin path olasılığı (log-space toplam = çarpımın log'u)."""
        seq = list(sequence)
        return float(sum(self.log_transition_prob(seq[i - 1], seq[i]) for i in range(1, len(seq))))

    def transition_log_probs(self, sequence: Sequence[str]) -> np.ndarray:
        """Adım adım geçiş log-olasılıkları (uzunluk = len(sequence) - 1)."""
        seq = list(sequence)
        return np.array([self.log_transition_prob(seq[i - 1], seq[i]) for i in range(1, len(seq))])
