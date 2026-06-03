"""FAZ 1 — Bölme (split) stratejisi testleri.

SKAB: StratifiedGroupKFold (yoksa GroupKFold) — aynı `source_file` aynı anda
train+test'te bulunmaz, anomaly oranı fold'lar arası dengeli.
BATADAL: zaman sıralı %60/20/20, sıra korunur, örtüşme yok.
"""
import numpy as np

from src.data.splits import skab_stratified_groupkfold, batadal_temporal_split


def test_groupkfold_no_source_file_leak():
    groups = np.repeat([f"f{i}" for i in range(6)], 10)
    y = np.random.default_rng(0).integers(0, 2, size=60)
    folds = skab_stratified_groupkfold(y, groups, n_splits=3)
    assert len(folds) == 3
    for train_idx, test_idx in folds:
        train_g = set(groups[train_idx])
        test_g = set(groups[test_idx])
        assert train_g.isdisjoint(test_g), "aynı source_file iki tarafta olamaz"
        # her fold train+test = tüm örnekler (partition), tekrar yok
        assert len(train_idx) + len(test_idx) == 60
        assert set(train_idx).isdisjoint(set(test_idx))


def test_stratified_groupkfold_balances_anomaly_ratio():
    rng = np.random.default_rng(2)
    groups = np.repeat([f"f{i}" for i in range(10)], 50)
    # dosya başına anomali oranı ~%30–39 (SKAB'a benzer, dengeli).
    y = np.concatenate([(rng.random(50) < (0.30 + 0.01 * i)).astype(int) for i in range(10)])
    folds = skab_stratified_groupkfold(y, groups, n_splits=5)
    test_ratios = [y[test_idx].mean() for _, test_idx in folds]
    assert np.std(test_ratios) < 0.1, "fold'lar arası anomaly oranı varyansı düşük olmalı"


def test_batadal_temporal_split_ratios_order_no_overlap():
    n = 100
    tr, va, te = batadal_temporal_split(n, ratios=(0.6, 0.2, 0.2))
    assert len(tr) == 60 and len(va) == 20 and len(te) == 20
    # zaman sırası korunur: train bloğu < valid bloğu < test bloğu
    assert tr[-1] + 1 == va[0]
    assert va[-1] + 1 == te[0]
    # örtüşme yok + tüm indeksler tam kapsanır
    assert set(tr).isdisjoint(va) and set(va).isdisjoint(te) and set(tr).isdisjoint(te)
    assert sorted(list(tr) + list(va) + list(te)) == list(range(n))


def test_batadal_temporal_split_indices_monotone():
    tr, va, te = batadal_temporal_split(50, ratios=(0.6, 0.2, 0.2))
    for block in (tr, va, te):
        assert list(block) == sorted(block), "her blok artan (monoton) indekslerden oluşmalı"
