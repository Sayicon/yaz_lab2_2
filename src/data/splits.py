"""Bölme (split) stratejileri ve sliding window üretimi.

- SKAB: `skab_stratified_groupkfold` — aynı `source_file` aynı anda train+test'te
  bulunmaz; mümkünse anomaly oranı fold'lar arası dengelenir (StratifiedGroupKFold).
- BATADAL: `batadal_temporal_split` — zaman sıralı %60/20/20, sıra korunur.
- `windowed_view` — sliding window'lar `source_file` sınırını aşmaz
  (bkz. docs/kritik-tasarim-kararlari.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import GroupKFold

try:  # sklearn >= 0.24
    from sklearn.model_selection import StratifiedGroupKFold
    _HAS_STRATIFIED = True
except ImportError:  # pragma: no cover
    _HAS_STRATIFIED = False


def skab_stratified_groupkfold(
    y: Sequence, groups: Sequence, n_splits: int = 5
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(train_idx, test_idx) çiftlerinin listesi.

    StratifiedGroupKFold mevcutsa onu (anomaly oranını dengeler), değilse
    GroupKFold kullanır. Her iki durumda da aynı `source_file` iki tarafta olamaz.
    Deterministiktir (shuffle yok).
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    X_dummy = np.zeros((len(y), 1))
    splitter = (
        StratifiedGroupKFold(n_splits=n_splits)
        if _HAS_STRATIFIED
        else GroupKFold(n_splits=n_splits)
    )
    return [
        (np.asarray(train_idx), np.asarray(test_idx))
        for train_idx, test_idx in splitter.split(X_dummy, y, groups)
    ]


def batadal_temporal_split(
    n_samples: int, ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zaman sıralı (train, valid, test) indeks blokları. Sıra korunur, örtüşme yok.

    Yuvarlama artığı test bloğuna gider. Çağıran, zaten zaman sıralı frame'i bu
    indekslerle dilimler.
    """
    n = int(n_samples)
    r_train, r_valid, _ = ratios
    n_train = int(round(n * r_train))
    n_valid = int(round(n * r_valid))
    train_idx = np.arange(0, n_train)
    valid_idx = np.arange(n_train, n_train + n_valid)
    test_idx = np.arange(n_train + n_valid, n)
    return train_idx, valid_idx, test_idx


@dataclass
class WindowedView:
    windows: np.ndarray  # (n_windows, window_size, n_features)
    starts: np.ndarray   # (n_windows,) her pencerenin başlangıç satır indeksi


def windowed_view(X, source_file: Sequence, window_size: int, stride: int = 1) -> WindowedView:
    """Sliding window'lar üret; hiçbir pencere `source_file` sınırını aşmaz.

    `source_file` ardışık bloklar halinde gruplanır (değişim noktası sınırdır) ve
    her blok içinde [start, start+window_size) pencereleri stride ile kayar.
    Dosya, pencereden kısaysa o bloktan pencere üretilmez.
    """
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    source_file = np.asarray(source_file)
    n, n_features = X.shape
    w = int(window_size)
    s = int(stride)

    starts: list[int] = []
    lo = 0
    while lo < n:
        hi = lo + 1
        while hi < n and source_file[hi] == source_file[lo]:
            hi += 1
        # [lo, hi) tek dosyaya ait ardışık blok
        start = lo
        while start + w <= hi:
            starts.append(start)
            start += s
        lo = hi

    starts_arr = np.asarray(starts, dtype=int)
    if starts_arr.size == 0:
        return WindowedView(
            windows=np.empty((0, w, n_features), dtype=X.dtype), starts=starts_arr
        )
    windows = np.stack([X[st:st + w] for st in starts_arr], axis=0)
    return WindowedView(windows=windows, starts=starts_arr)
