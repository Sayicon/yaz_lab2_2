"""FAZ 1 — Data leakage'in mekanik doğrulaması.

scaler/PCA'nın altında yatan sklearn `fit()` çağrılarını mock'la izleriz ve
`fit()`'in **yalnızca** train verisini argüman olarak gördüğünü, valid/test'in
asla fit'e geçmediğini assert ederiz (bkz. docs/mimari-ilkeleri.md).
"""
from unittest import mock

import numpy as np
import sklearn.decomposition
import sklearn.preprocessing

from src.data.preprocessing import Normalizer, PCAReducer


def test_scaler_fit_only_sees_train():
    train = np.arange(30, dtype=float).reshape(10, 3)
    valid = np.full((4, 3), 99.0)
    test = np.full((4, 3), -99.0)

    captured = []
    real_fit = sklearn.preprocessing.StandardScaler.fit

    def spy_fit(self, X, *args, **kwargs):
        captured.append(np.asarray(X, dtype=float).copy())
        return real_fit(self, X, *args, **kwargs)

    with mock.patch.object(sklearn.preprocessing.StandardScaler, "fit", spy_fit):
        norm = Normalizer()
        norm.fit(train)
        norm.transform(valid)
        norm.transform(test)

    assert len(captured) == 1, "fit tam olarak bir kez (train'de) çağrılmalı"
    assert np.array_equal(captured[0], train)
    for arr in captured:
        assert not np.array_equal(arr, valid)
        assert not np.array_equal(arr, test)


def test_pca_fit_only_sees_train():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(40, 4))
    valid = rng.normal(size=(8, 4))
    test = rng.normal(size=(8, 4))

    captured = []
    real_fit = sklearn.decomposition.PCA.fit

    def spy_fit(self, X, *args, **kwargs):
        captured.append(np.asarray(X, dtype=float).copy())
        return real_fit(self, X, *args, **kwargs)

    with mock.patch.object(sklearn.decomposition.PCA, "fit", spy_fit):
        pca = PCAReducer(n_components=1)
        pca.fit(train)
        pca.transform(valid)
        pca.transform(test)

    assert len(captured) == 1, "PCA.fit tam olarak bir kez (train'de) çağrılmalı"
    assert np.array_equal(captured[0], train)
    for arr in captured:
        assert not np.array_equal(arr, valid)
        assert not np.array_equal(arr, test)
