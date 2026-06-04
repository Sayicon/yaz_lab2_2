"""Açıklanabilirlik — confidence score + Low/Medium/High etiketi.

`ConfidenceScorer`: fit edilmiş `AutomatonClassifier`'ın train_scores_ dağılımını
referans alır. Her log-olasılık için:
  - `percentile_rank(log_prob)` : train dağılımında kaçıncı yüzdelikte (0–100).
  - `label(log_prob)`           : "Low" / "Medium" / "High" (eşikler config'ten).
  - `score_sequence(signal, src)`: her sample için tam kayıt döndürür.

Eşik mantığı (default: low_percentile=25, high_percentile=75):
  - rank < low_percentile  → "Low"  (olağandışı, düşük güven)
  - rank > high_percentile → "High" (sıradan, yüksek güven)
  - arada                  → "Medium"
Bkz. docs/kritik-tasarim-kararlari.md (anomaly threshold, log-space).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from src.automata.classifier import AutomatonClassifier
from src.explainability.decision_trace import trace


class ConfidenceScorer:
    def __init__(
        self,
        clf: AutomatonClassifier,
        low_percentile: float = 25.0,
        high_percentile: float = 75.0,
    ) -> None:
        if clf.train_scores_ is None or clf.train_scores_.size == 0:
            raise ValueError("ConfidenceScorer için fit edilmiş bir classifier gerekli (train_scores_ dolu).")
        self.clf = clf
        self.low_percentile = float(low_percentile)
        self.high_percentile = float(high_percentile)
        self._train_scores = clf.train_scores_
        self._low_thresh = float(np.percentile(self._train_scores, low_percentile))
        self._high_thresh = float(np.percentile(self._train_scores, high_percentile))

    def percentile_rank(self, log_prob: float) -> float:
        """log_prob'un train dağılımındaki yüzdelik sırası (0–100)."""
        return float(np.mean(self._train_scores <= log_prob) * 100.0)

    def label(self, log_prob: float) -> str:
        """log_prob için Low / Medium / High etiketi."""
        if log_prob <= self._low_thresh:
            return "Low"
        if log_prob >= self._high_thresh:
            return "High"
        return "Medium"

    def score_sequence(self, series_1d, source_file) -> List[Dict[str, Any]]:
        """Her sample için log_probability + percentile_rank + label içeren kayıt listesi."""
        records = trace(series_1d, source_file, self.clf)
        result = []
        for rec in records:
            lp = rec["log_probability"]
            result.append({
                "time_step": rec["time_step"],
                "log_probability": lp,
                "percentile_rank": self.percentile_rank(lp),
                "label": self.label(lp),
                "decision": rec["decision"],
            })
        return result
