"""FAZ 1 — Gaussian gürültü enjeksiyonu testleri.

Gürültü normalize **sonrası** uygulanır; sigma her sensörün train std'sine
oran olarak verilir: noise ~ N(0, (sigma_ratio · train_std)^2). Seed ile
tekrarlanabilir (bkz. docs/kritik-tasarim-kararlari.md).
"""
import numpy as np

from src.data.noise import add_gaussian_noise


def test_noise_scale_matches_sigma_ratio_times_train_std():
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 1.0, size=(20000, 3))
    train_std = np.array([1.0, 2.0, 0.5])
    sigma_ratio = 0.10
    Xn = add_gaussian_noise(X, sigma_ratio, train_std, seed=123)
    emp_std = (Xn - X).std(axis=0)
    expected = sigma_ratio * train_std
    assert np.allclose(emp_std, expected, rtol=0.1)
    assert Xn.shape == X.shape


def test_noise_reproducible_with_seed():
    X = np.zeros((100, 2))
    std = np.array([1.0, 1.0])
    a = add_gaussian_noise(X, 0.2, std, seed=7)
    b = add_gaussian_noise(X, 0.2, std, seed=7)
    c = add_gaussian_noise(X, 0.2, std, seed=8)
    assert np.array_equal(a, b)          # aynı seed → aynı gürültü
    assert not np.array_equal(a, c)      # farklı seed → farklı gürültü


def test_noise_does_not_mutate_input():
    X = np.ones((10, 2))
    original = X.copy()
    _ = add_gaussian_noise(X, 0.1, np.array([1.0, 1.0]), seed=1)
    assert np.array_equal(X, original), "girdi dizisi yerinde değiştirilmemeli"
