"""SAX (Symbolic Aggregate approXimation) — durumlu sembolizasyon.

`fit(train)` breakpoint'leri belirleyip saklar; `transform(X)` bu breakpoint'lerle
digitize eder. Bu ayrım leakage'i mimari olarak imkânsız kılar: test verisi
breakpoint'i değiştiremez (yalnızca train'de fit edilir).

- `strategy="normal"` (default): veri-bağımsız gauss quantile breakpoint'leri —
  pyts'in normal stratejisiyle aynı eşikler (`scipy.stats.norm.ppf`). Sinyal zaten
  train-fit `Normalizer` ile standartlaştırıldığı için normal varsayımı tutarlıdır.
- `strategy="quantile"`: train quantile'ları. `strategy="uniform"`: train min–max linspace.

Bkz. docs/kritik-tasarim-kararlari.md (SAX strategy=normal, breakpoint'ler train-fit).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

_LETTERS = "abcdefghijklmnopqrstuvwxyz"


class SAX:
    """Tek boyutlu sinyali alfabeden sembollere çevirir (digitize)."""

    def __init__(self, alphabet_size: int = 3, strategy: str = "normal") -> None:
        if not 2 <= alphabet_size <= len(_LETTERS):
            raise ValueError(f"alphabet_size 2–{len(_LETTERS)} aralığında olmalı: {alphabet_size}")
        self.alphabet_size = int(alphabet_size)
        self.strategy = strategy
        self.alphabet_ = [_LETTERS[i] for i in range(self.alphabet_size)]
        self.breakpoints_: np.ndarray | None = None

    def fit(self, X) -> "SAX":
        x = np.asarray(X, dtype=float).ravel()
        # eşit olasılıklı |alphabet| bölge için iç quantile noktaları
        q = np.linspace(0.0, 1.0, self.alphabet_size + 1)[1:-1]
        if self.strategy == "normal":
            self.breakpoints_ = norm.ppf(q)              # veri-bağımsız (teorik gauss)
        elif self.strategy == "quantile":
            self.breakpoints_ = np.quantile(x, q)        # train dağılımından
        elif self.strategy == "uniform":
            lo, hi = float(x.min()), float(x.max())
            self.breakpoints_ = lo + (hi - lo) * q       # train min–max aralığı
        else:
            raise ValueError(f"Bilinmeyen SAX strategy: {self.strategy!r}")
        return self

    def transform(self, X) -> np.ndarray:
        if self.breakpoints_ is None:
            raise RuntimeError("SAX.transform öncesi fit çağrılmalı (breakpoint'ler train'de öğrenilir).")
        x = np.asarray(X, dtype=float).ravel()
        idx = np.digitize(x, self.breakpoints_)          # saklanan train breakpoint'leri
        return np.array([self.alphabet_[i] for i in idx])

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)
