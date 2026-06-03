"""Gaussian gürültü enjeksiyonu (noise senaryosu).

Gürültü normalize **sonrası** uygulanır; sigma her sensörün train std'sine oran
olarak verilir: noise ~ N(0, (sigma_ratio · train_std)^2). Seed ile tekrarlanabilir
(bkz. docs/kritik-tasarim-kararlari.md). Girdi dizisi yerinde değiştirilmez.
"""
from __future__ import annotations

import numpy as np


def add_gaussian_noise(X, sigma_ratio: float, train_std, seed: int | None = None) -> np.ndarray:
    """X'e sütun-bazlı Gaussian gürültü ekle.

    Args:
        X: (n_samples, n_features) dizi (normalize edilmiş).
        sigma_ratio: gürültü ölçeği oranı (config'ten; default deney 0.10).
        train_std: (n_features,) train std vektörü — sigma = sigma_ratio · train_std.
        seed: tekrarlanabilirlik için (np.random.default_rng).

    Returns:
        Gürültü eklenmiş yeni dizi (X kopyalanır, mutasyon yok).
    """
    X = np.asarray(X, dtype=float)
    train_std = np.asarray(train_std, dtype=float)
    rng = np.random.default_rng(seed)
    sigma = sigma_ratio * train_std  # sütun-bazlı ölçek (broadcast)
    noise = rng.standard_normal(X.shape) * sigma
    return X + noise
