"""Ön işleme: normalize, PCA ve NaN/Inf politikası.

İlke (docs/mimari-ilkeleri.md): `Normalizer` ve `PCAReducer` yalnızca train'de
`fit` edilir; valid/test'e train istatistikleriyle `transform` uygulanır. Bu
sınıflar leakage'i mimari olarak imkânsız kılmak için fit/transform'u ayırır.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class Normalizer:
    """StandardScaler sarmalayıcı — fit(train) → transform(her yer)."""

    def __init__(self) -> None:
        self._scaler = StandardScaler()

    def fit(self, X) -> "Normalizer":
        self._scaler.fit(np.asarray(X, dtype=float))
        return self

    def transform(self, X) -> np.ndarray:
        return self._scaler.transform(np.asarray(X, dtype=float))

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)


class PCAReducer:
    """PCA sarmalayıcı — otomata için varsayılan n_components=1 (bkz. DECISIONS #9)."""

    def __init__(self, n_components: int = 1) -> None:
        self.n_components = n_components
        self._pca = PCA(n_components=n_components)

    def fit(self, X) -> "PCAReducer":
        self._pca.fit(np.asarray(X, dtype=float))
        return self

    def transform(self, X) -> np.ndarray:
        return self._pca.transform(np.asarray(X, dtype=float))

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        return self._pca.explained_variance_ratio_


def apply_nan_policy(frame: pd.DataFrame, columns: Iterable[str], policy: str) -> pd.DataFrame:
    """Sensör sütunlarındaki NaN/Inf'i politikaya göre temizler.

    'drop'  → NaN/Inf içeren satırları at.
    'ffill' → ileri doldur (baştaki boşluk için bfill), kalan NaN'i at.

    Inf değerler önce NaN'e çevrilir. İndeks sıfırlanır (pozisyonel pencere için).
    """
    frame = frame.copy()
    cols = list(columns)
    frame[cols] = frame[cols].replace([np.inf, -np.inf], np.nan)
    if policy == "drop":
        frame = frame.dropna(subset=cols)
    elif policy == "ffill":
        frame[cols] = frame[cols].ffill().bfill()
        frame = frame.dropna(subset=cols)
    else:
        raise ValueError(f"Bilinmeyen nan_policy: {policy!r} (beklenen 'drop' veya 'ffill').")
    return frame.reset_index(drop=True)
