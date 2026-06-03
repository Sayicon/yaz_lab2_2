"""Olasılıksal otomata sınıflandırıcı — SAX + pattern + transition + threshold.

`fit`: train 1D sinyalden (genelde PCA → PC1) SAX breakpoint'lerini öğrenir, pattern
stream çıkarır, transition matrix kurar; train geçiş log-olasılıklarının dağılımından
anomaly threshold'unu belirler (default: 5. percentile, config'ten override edilebilir).

`predict`: aynı sembolizasyonla her pattern (window) için gelen geçişin log-olasılığını
hesaplar; eşik altı pencereler anomali sayılır ve pencerenin kapsadığı tüm sample'lara
yayılır (window-level → sample-level broadcast → DL ile aynı uzunlukta çıktı). Sözlükte
olmayan pattern'lar en yakın bilinen pattern'a eşlenir (unseen handling).
Bkz. docs/kritik-tasarim-kararlari.md (granülarite, threshold, log-space, unseen).
"""
from __future__ import annotations

from typing import List, Mapping, Optional

import numpy as np

from .pattern_extractor import PatternStream, extract_patterns
from .sax import SAX
from .transition_matrix import TransitionMatrix
from .unseen_handler import map_to_nearest


class AutomatonClassifier:
    def __init__(
        self,
        *,
        window_size: int = 4,
        stride: int = 1,
        alphabet_size: int = 3,
        sax_strategy: str = "normal",
        numerosity_reduction: bool = False,
        laplace_alpha: float = 1.0,
        anomaly_threshold_percentile: float = 5,
        threshold: Optional[float] = None,
    ) -> None:
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.alphabet_size = int(alphabet_size)
        self.sax_strategy = sax_strategy
        self.numerosity_reduction = bool(numerosity_reduction)
        self.laplace_alpha = float(laplace_alpha)
        self.anomaly_threshold_percentile = float(anomaly_threshold_percentile)
        self._threshold_override = threshold
        # fit sonrası doldurulur:
        self.sax: Optional[SAX] = None
        self.transition_matrix: Optional[TransitionMatrix] = None
        self.known_patterns_: List[str] = []
        self._known_set: set = set()
        self.train_scores_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None

    @classmethod
    def from_config(cls, cfg: Mapping) -> "AutomatonClassifier":
        """config/model/automata.yaml anahtarlarından sınıflandırıcı kurar."""
        return cls(
            window_size=cfg.get("window_size", 4),
            stride=cfg.get("stride", 1),
            alphabet_size=cfg.get("alphabet_size", 3),
            sax_strategy=cfg.get("sax_strategy", "normal"),
            numerosity_reduction=cfg.get("numerosity_reduction", False),
            laplace_alpha=cfg.get("laplace_alpha", 1.0),
            anomaly_threshold_percentile=cfg.get("anomaly_threshold_percentile", 5),
            threshold=cfg.get("threshold", None),
        )

    # ----------------------------------------------------------------- iç
    def _build_stream(self, series_1d, source_file) -> PatternStream:
        symbols = self.sax.transform(np.asarray(series_1d, dtype=float).ravel())
        return extract_patterns(
            symbols, source_file, self.window_size, self.stride, self.numerosity_reduction
        )

    def _resolve(self, pattern: str) -> str:
        """Bilinen pattern'ı aynen, bilinmeyeni en yakın bilinene eşler."""
        if pattern in self._known_set:
            return pattern
        return map_to_nearest(pattern, self.known_patterns_)

    # --------------------------------------------------------------- fit
    def fit(self, series_1d, source_file) -> "AutomatonClassifier":
        series_1d = np.asarray(series_1d, dtype=float).ravel()
        source_file = np.asarray(source_file)

        self.sax = SAX(alphabet_size=self.alphabet_size, strategy=self.sax_strategy).fit(series_1d)
        stream = self._build_stream(series_1d, source_file)
        self.transition_matrix = TransitionMatrix(self.laplace_alpha).fit(
            stream.patterns, groups=stream.groups
        )
        self.known_patterns_ = self.transition_matrix.states
        self._known_set = set(self.known_patterns_)

        # train geçiş log-olasılıkları (grup-içi ardışık pattern'lar) → eşik dağılımı
        scores = self._window_scores(stream.patterns, stream.groups)
        self.train_scores_ = scores

        if self._threshold_override is not None:
            self.threshold_ = float(self._threshold_override)
        elif scores.size > 0:
            self.threshold_ = float(np.percentile(scores, self.anomaly_threshold_percentile))
        else:
            self.threshold_ = float("-inf")  # hiç geçiş yoksa hiçbir şey işaretlenmez
        return self

    def _window_scores(self, patterns, groups, resolve: bool = False) -> np.ndarray:
        scores: List[float] = []
        for i in range(1, len(patterns)):
            if groups[i] != groups[i - 1]:
                continue  # grup başı: gelen geçiş yok
            a = self._resolve(patterns[i - 1]) if resolve else patterns[i - 1]
            b = self._resolve(patterns[i]) if resolve else patterns[i]
            scores.append(self.transition_matrix.log_transition_prob(a, b))
        return np.asarray(scores, dtype=float)

    # ----------------------------------------------------------- predict
    def predict(self, series_1d, source_file) -> np.ndarray:
        """Sample-level binary etiket dizisi (0/1), uzunluk = len(series_1d)."""
        if self.transition_matrix is None:
            raise RuntimeError("predict öncesi fit çağrılmalı.")
        series_1d = np.asarray(series_1d, dtype=float).ravel()
        source_file = np.asarray(source_file)
        n = len(series_1d)

        labels = np.zeros(n, dtype=int)
        if not self._known_set:
            return labels  # boş otomata → her şey normal

        stream = self._build_stream(series_1d, source_file)
        patterns, starts, groups = stream.patterns, stream.starts, stream.groups
        w = self.window_size

        for i in range(1, len(patterns)):
            if groups[i] != groups[i - 1]:
                continue
            score = self.transition_matrix.log_transition_prob(
                self._resolve(patterns[i - 1]), self._resolve(patterns[i])
            )
            if score < self.threshold_:
                lo = int(starts[i])
                labels[lo:lo + w] = 1  # window içi sample'lara broadcast (OR semantiği)
        return labels

    # --------------------------------------------------------- yardımcı
    def path_log_prob(self, states) -> float:
        """Bir state dizisinin log-space path olasılığı (transition matrix'e delege)."""
        if self.transition_matrix is None:
            raise RuntimeError("path_log_prob öncesi fit çağrılmalı.")
        return self.transition_matrix.path_log_prob(states)
