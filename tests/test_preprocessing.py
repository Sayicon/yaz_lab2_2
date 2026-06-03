"""FAZ 1 — Ön işleme (Normalizer, PCAReducer) testleri.

Kritik ilke: scaler/PCA yalnızca train'de fit edilir, valid/test'e train
istatistikleriyle transform uygulanır (bkz. docs/mimari-ilkeleri.md). Leakage'in
mekanik (mock'lu) doğrulaması ayrıca tests/test_data_leakage.py içindedir.
"""
import numpy as np

from src.data.preprocessing import Normalizer, PCAReducer


def test_normalizer_train_mean_zero_std_one():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 2.0, size=(200, 3))
    norm = Normalizer()
    Xtr = norm.fit_transform(train)
    assert np.allclose(Xtr.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(Xtr.std(axis=0), 1.0, atol=1e-6)


def test_normalizer_transform_uses_train_statistics():
    rng = np.random.default_rng(1)
    train = rng.normal(5.0, 2.0, size=(200, 3))
    valid = rng.normal(-3.0, 4.0, size=(60, 3))
    norm = Normalizer()
    norm.fit(train)
    Xva = norm.transform(valid)
    # valid, train mean/std ile dönüştürülür (StandardScaler ddof=0).
    expected = (valid - train.mean(axis=0)) / train.std(axis=0)
    assert np.allclose(Xva, expected, atol=1e-6)


def test_pca_reducer_default_one_component():
    rng = np.random.default_rng(2)
    train = rng.normal(0.0, 1.0, size=(300, 5))
    valid = rng.normal(0.0, 1.0, size=(50, 5))
    pca = PCAReducer(n_components=1)
    Ztr = pca.fit_transform(train)
    Zva = pca.transform(valid)
    assert Ztr.shape == (300, 1)
    assert Zva.shape == (50, 1)


def test_pca_transform_consistent_after_fit():
    rng = np.random.default_rng(3)
    train = rng.normal(0.0, 1.0, size=(120, 4))
    pca = PCAReducer(n_components=1)
    a = pca.fit_transform(train)
    b = pca.transform(train)
    assert np.allclose(a, b, atol=1e-9)
