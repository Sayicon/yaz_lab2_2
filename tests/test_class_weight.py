"""FAZ 6 — Sınıf ağırlıklandırma (dengesiz veride DL çöküşünü önler).

BATADAL (%5 anomali) gibi aşırı dengesiz veride düz CrossEntropy modeli "hep normal"
diyerek çöküyordu (F1=0). `balanced` sınıf ağırlığı (sklearn formülü) pozitif sınıfa
daha çok ağırlık verir; `class_weight` config'ten gelir (hard-code yok).
Bkz. docs/kritik-tasarim-kararlari.md, docs/DECISIONS.md, HATA-006.
"""
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from src.models.dl_trainer import arrays_to_loader, balanced_class_weight, train
from src.models.lstm import LSTMClassifier


def test_balanced_weight_matches_sklearn():
    y = np.array([0] * 90 + [1] * 10)
    expected = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    got = balanced_class_weight(y, n_classes=2)
    assert np.allclose(got, expected)
    assert got[1] > got[0]  # azınlık (anomali) sınıfı daha ağır


def test_balanced_weight_handles_missing_class():
    # Train fold'unda hiç pozitif yoksa bölme patlamasın (count=0 → 1'e çekilir)
    y = np.array([0] * 20)
    w = balanced_class_weight(y, n_classes=2)
    assert np.all(np.isfinite(w))


def test_train_accepts_class_weight():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4, 3))
    y = (rng.random(40) < 0.2).astype(int)
    loader = arrays_to_loader(X, y, batch_size=8, seed=0)
    model = LSTMClassifier.from_config(
        {"name": "lstm", "hidden_size": 8, "num_layers": 1, "seq_len": 4},
        n_features=3, n_classes=2, seed=0)
    hist = train(model, loader, epochs=2, learning_rate=1e-3, class_weight=[0.5, 5.0])
    assert len(hist["train_loss"]) == 2  # ağırlıkla eğitim hatasız koşar


def test_class_weight_recovers_positives_on_imbalanced():
    """Ayrılabilir ama dengesiz veride ağırlıklı eğitim en az bir pozitif tahmin eder."""
    rng = np.random.default_rng(1)
    n = 200
    y = (rng.random(n) < 0.1).astype(int)            # ~%10 pozitif
    # pozitifler belirgin biçimde kaydırılmış → öğrenilebilir sinyal
    X = rng.normal(size=(n, 4, 2))
    X[y == 1] += 4.0
    loader = arrays_to_loader(X, y, batch_size=16, shuffle=True, seed=1)
    model = LSTMClassifier.from_config(
        {"name": "lstm", "hidden_size": 16, "num_layers": 1, "seq_len": 4},
        n_features=2, n_classes=2, seed=1)
    w = balanced_class_weight(y, n_classes=2)
    train(model, loader, epochs=15, learning_rate=5e-3, class_weight=w, seed=1)
    preds = model.predict(X)
    assert preds.sum() > 0  # "hep normal" çöküşü yok
