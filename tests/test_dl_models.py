"""FAZ 3 — Derin öğrenme modelleri (LSTM, 1D-CNN) + ortak trainer testleri.

İlkeler (docs/mimari-ilkeleri.md): hyperparam'lar config'ten, reproducibility
(sabit seed + deterministik flag'ler), data leakage yok. Modeller `BaseModel`
arayüzünü uygular; ortak training loop `dl_trainer` içinde (early stopping, AdamW,
NaN/Inf guard, checkpoint). Pencere girdisi FAZ 1 `windowed_view` ile uyumlu ve
`source_file` sınırına saygılı.
"""
import numpy as np
import pytest
import torch

from src.models.base import BaseModel
from src.models.lstm import LSTMClassifier
from src.models.cnn1d import CNN1DClassifier
from src.models.dl_trainer import set_seed, train, arrays_to_loader
from src.data.splits import windowed_view

SEED = 42
N_FEATURES = 5
SEQ_LEN = 4
N_CLASSES = 2


def _synthetic_windows(n, seq_len=SEQ_LEN, n_features=N_FEATURES, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, seq_len, n_features)).astype("float32")
    y = rng.integers(0, N_CLASSES, size=n)
    return X, y


# --------------------------------------------------------- forward pass şekli
def test_lstm_forward_output_shape():
    set_seed(SEED)
    model = LSTMClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN)
    out = model(torch.randn(8, SEQ_LEN, N_FEATURES))
    assert out.shape == (8, N_CLASSES)


def test_cnn1d_forward_output_shape():
    set_seed(SEED)
    model = CNN1DClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN)
    out = model(torch.randn(8, SEQ_LEN, N_FEATURES))
    assert out.shape == (8, N_CLASSES)


def test_models_implement_base_interface():
    m = LSTMClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN)
    assert isinstance(m, BaseModel)
    for method in ("fit", "predict", "predict_proba", "save", "load"):
        assert callable(getattr(m, method))


def test_predict_proba_is_probability_distribution():
    set_seed(SEED)
    model = CNN1DClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN)
    X, _ = _synthetic_windows(12, seed=10)
    proba = model.predict_proba(X)
    assert proba.shape == (12, N_CLASSES)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert (proba >= 0).all()


# ------------------------------------------------------------ reproducibility
def test_training_reproducible_with_fixed_seed():
    X, y = _synthetic_windows(128, seed=1)
    Xv, yv = _synthetic_windows(40, seed=2)

    def run():
        set_seed(SEED)
        model = LSTMClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN,
                               hidden_size=16, num_layers=1, seed=SEED)
        train_loader = arrays_to_loader(X, y, batch_size=32, shuffle=True, seed=SEED)
        val_loader = arrays_to_loader(Xv, yv, batch_size=32, shuffle=False)
        history = train(model, train_loader, val_loader, epochs=3,
                        learning_rate=1e-3, weight_decay=0.0, seed=SEED, device="cpu")
        return history["val_loss"]

    assert run() == run()  # CPU + sabit seed → bit-aynı val loss


# -------------------------------------------------------------- early stopping
def test_early_stopping_triggers_on_no_improvement():
    X, y = _synthetic_windows(64, seed=3)
    Xv, yv = _synthetic_windows(32, seed=4)
    set_seed(SEED)
    model = LSTMClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN,
                           hidden_size=8, num_layers=1, seed=SEED)
    train_loader = arrays_to_loader(X, y, batch_size=32, shuffle=False)
    val_loader = arrays_to_loader(Xv, yv, batch_size=32, shuffle=False)
    # learning_rate=0 → ağırlık güncellenmez → val loss hiç iyileşmez → patience+1'de durur
    history = train(model, train_loader, val_loader, epochs=50,
                    learning_rate=0.0, weight_decay=0.0, patience=5, seed=SEED, device="cpu")
    assert len(history["val_loss"]) == 6   # 1 (ilk best) + 5 (no-improve)
    assert len(history["val_loss"]) < 50


# ------------------------------------------------------ pencere girdisi + sınır
def test_window_input_shape_and_boundary_respected():
    n, n_features = 20, N_FEATURES
    X = np.random.default_rng(6).normal(size=(n, n_features)).astype("float32")
    source_file = np.array(["A"] * 12 + ["B"] * 8)
    view = windowed_view(X, source_file, window_size=SEQ_LEN, stride=1)

    assert view.windows.ndim == 3
    assert view.windows.shape[1:] == (SEQ_LEN, n_features)
    # A → 12-4+1=9, B → 8-4+1=5 → 14 pencere; hiçbiri dosya sınırını aşmaz
    assert view.windows.shape[0] == 14
    for s in view.starts:
        assert len(set(source_file[s:s + SEQ_LEN])) == 1

    set_seed(SEED)
    model = LSTMClassifier(n_features=n_features, n_classes=N_CLASSES, seq_len=SEQ_LEN, seed=SEED)
    proba = model.predict_proba(view.windows)
    assert proba.shape == (14, N_CLASSES)


# -------------------------------------------------------------- NaN/Inf guard
def test_nan_loss_guard_raises():
    X, y = _synthetic_windows(32, seed=5)
    X[0, 0, 0] = np.nan          # NaN girdi → NaN loss
    set_seed(SEED)
    model = LSTMClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN,
                           hidden_size=8, num_layers=1, seed=SEED)
    train_loader = arrays_to_loader(X, y, batch_size=32, shuffle=False)
    with pytest.raises(ValueError, match="NaN"):
        train(model, train_loader, None, epochs=2, learning_rate=1e-3, seed=SEED, device="cpu")


# ------------------------------------------------------------ checkpoint i/o
def test_checkpoint_save_load_preserves_predictions(tmp_path):
    X, y = _synthetic_windows(48, seed=7)
    set_seed(SEED)
    model = LSTMClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN,
                           hidden_size=8, num_layers=1, seed=SEED)
    train_loader = arrays_to_loader(X, y, batch_size=16, shuffle=False)
    train(model, train_loader, None, epochs=2, learning_rate=1e-3, seed=SEED, device="cpu")

    Xtest, _ = _synthetic_windows(10, seed=8)
    pred_before = model.predict(Xtest)
    proba_before = model.predict_proba(Xtest)

    path = tmp_path / "lstm.pt"
    model.save(path)

    set_seed(123)  # farklı init → farklı ağırlık
    reloaded = LSTMClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN,
                              hidden_size=8, num_layers=1, seed=123)
    reloaded.load(path)
    pred_after = reloaded.predict(Xtest)
    proba_after = reloaded.predict_proba(Xtest)

    assert np.array_equal(pred_before, pred_after)
    assert np.allclose(proba_before, proba_after, atol=1e-6)


# ----------------------------------------------------------- CNN1D eğitim smoke
def test_cnn1d_training_runs_and_returns_history():
    X, y = _synthetic_windows(64, seed=9)
    Xv, yv = _synthetic_windows(24, seed=11)
    set_seed(SEED)
    model = CNN1DClassifier(n_features=N_FEATURES, n_classes=N_CLASSES, seq_len=SEQ_LEN, seed=SEED)
    train_loader = arrays_to_loader(X, y, batch_size=16, shuffle=False)
    val_loader = arrays_to_loader(Xv, yv, batch_size=16, shuffle=False)
    history = train(model, train_loader, val_loader, epochs=3,
                    learning_rate=1e-3, weight_decay=0.0, seed=SEED, device="cpu")
    assert len(history["train_loss"]) == 3
    assert len(history["val_loss"]) == 3
    assert all(np.isfinite(history["val_loss"]))
