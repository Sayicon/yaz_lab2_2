"""Tek deney koşucusu (glue layer) — bir (model, seed, senaryo) çalıştırır.

Akış: load → split → preprocess → (scenario) → train → evaluate → (otomata: explain)
→ save. `output_dir/metrics.json` zaten varsa **resume**: yeniden hesaplamadan döner
(Colab timeout fallback). Çıktılar: metrics.json, config.json, predictions.parquet
(source_file/row_index indeksli), otomata için decisions.jsonl.

Açıklanabilirlik (decision trace) yalnızca otomata için üretilir (DL kara kutu);
metrikler her iki model türü için. Hydra @main wrapper config'i çözüp run_single'a verir.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Tuple

import numpy as np

from src.data.dataset import LoadedDataset
from src.data.noise import add_gaussian_noise
from src.data.preprocessing import Normalizer, PCAReducer
from src.data.splits import (
    batadal_temporal_split,
    skab_stratified_groupkfold,
    windowed_view,
)
from src.evaluation.metrics import classification_metrics
from src.evaluation.reporters import predictions_frame, save_predictions


def _to_dict(cfg) -> dict:
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)
    except Exception:  # pragma: no cover
        pass
    return dict(cfg)


def _load_dataset(cfg: dict) -> LoadedDataset:
    from src.data.batadal_loader import load_batadal
    from src.data.skab_loader import load_skab

    data_cfg = cfg["data"]
    name = data_cfg["name"]
    data_root = Path(cfg.get("paths", {}).get("data_root", "data"))
    if name == "skab":
        return load_skab(data_root / "skab", data_cfg)
    if name == "batadal":
        return load_batadal(data_root / "batadal", data_cfg)
    raise ValueError(f"Bilinmeyen veri seti: {name!r}")


def _make_split(data_name, y, src, exp_cfg, seed) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Veri setine göre (train, valid, test) indeksleri."""
    if data_name == "skab":
        n_splits = int(exp_cfg.get("skab_n_splits", 5))
        fold = int(exp_cfg.get("fold", 0))
        folds = skab_stratified_groupkfold(y, src, n_splits=n_splits)
        train_idx, test_idx = folds[fold]
        cut = int(len(train_idx) * 0.8)  # train'in son %20'si → valid (DL early stopping)
        return np.asarray(train_idx[:cut]), np.asarray(train_idx[cut:]), np.asarray(test_idx)
    ratios = tuple(exp_cfg.get("batadal_split", [0.6, 0.2, 0.2]))
    return batadal_temporal_split(len(y), ratios=ratios)


def _run_automata(Xn, y, src, train_idx, test_idx, model_cfg, exp_cfg, scenario):
    from src.automata.classifier import AutomatonClassifier
    from src.data.unseen_synthesizer import synthesize_unseen
    from src.explainability.decision_trace import trace

    pca = PCAReducer(n_components=int(model_cfg.get("pca_components", 1))).fit(Xn[train_idx])
    signal = pca.transform(Xn).ravel()

    clf = AutomatonClassifier.from_config(model_cfg).fit(signal[train_idx], src[train_idx])
    test_signal = signal[test_idx]
    test_src = src[test_idx]

    y_pred = clf.predict(test_signal, test_src)
    y_true = y[test_idx]
    metrics = classification_metrics(y_true, y_pred)

    # senaryo: doğal unseen oranı (test pattern'larının sözlük dışı kalanı)
    if scenario == "unseen":
        from src.automata.pattern_extractor import extract_patterns
        symbols = clf.sax.transform(test_signal)
        stream = extract_patterns(symbols, test_src, clf.window_size, clf.stride,
                                  clf.numerosity_reduction)
        unseen = [p for p in stream.patterns if p not in clf._known_set]
        rate = len(unseen) / max(len(stream.patterns), 1)
        metrics["natural_unseen_rate"] = float(rate)
        metrics["synthetic_unseen_count"] = len(
            synthesize_unseen(unseen, exp_cfg.get("synthetic_corruption_rate", 0.2), seed=0)
        )

    decisions = trace(test_signal, test_src, clf)
    return metrics, y_true, y_pred, test_idx, test_src, decisions


def _run_dl(Xn, y, src, train_idx, valid_idx, test_idx, model_cfg, seed, device="auto"):
    from src.models.cnn1d import CNN1DClassifier
    from src.models.dl_trainer import arrays_to_loader, balanced_class_weight, set_seed
    from src.models.gru import GRUClassifier
    from src.models.lstm import LSTMClassifier

    set_seed(seed)
    name = model_cfg["name"]
    seq_len = int(model_cfg.get("seq_len", 4))
    ctor = {"lstm": LSTMClassifier, "cnn1d": CNN1DClassifier, "gru": GRUClassifier}[name]

    def windows_for(idx):
        view = windowed_view(Xn[idx], src[idx], window_size=seq_len, stride=1)
        labels = np.array([y[idx[s + seq_len - 1]] for s in view.starts], dtype=int)
        return view.windows, labels, view.starts

    Xtr, ytr, _ = windows_for(train_idx)
    Xte, yte, te_starts = windows_for(test_idx)
    has_valid = len(valid_idx) >= seq_len
    if has_valid:
        Xva, yva, _ = windows_for(valid_idx)

    n_features = Xn.shape[1]
    batch_size = int(model_cfg.get("batch_size", 64))
    model = ctor.from_config(model_cfg, n_features=n_features, n_classes=2, seed=seed)
    train_loader = arrays_to_loader(Xtr, ytr, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = arrays_to_loader(Xva, yva, batch_size=batch_size) if has_valid else None
    # dengesiz veride (BATADAL %5) çöküşü önlemek için config-driven sınıf ağırlığı
    cw = None
    if str(model_cfg.get("class_weight", "balanced")).lower() == "balanced":
        cw = balanced_class_weight(ytr, n_classes=2)
    model.fit(train_loader, val_loader, seed=seed, device=device, class_weight=cw)  # 'auto' → GPU varsa cuda

    window_pred = model.predict(Xte)
    # window kararını kapsadığı sample'lara yay (en güncel pencere üzerine yazar)
    sample_pred = np.zeros(len(test_idx), dtype=int)
    for wp, start in zip(window_pred, te_starts):
        sample_pred[start:start + seq_len] = int(wp)

    y_true = y[test_idx]
    metrics = classification_metrics(y_true, sample_pred)
    return metrics, y_true, sample_pred, test_idx, src[test_idx]


def run_single(cfg, output_dir=None, dataset: Optional[LoadedDataset] = None) -> dict:
    cfg = _to_dict(cfg)
    out = Path(output_dir) if output_dir is not None else None

    # --- resume: metrics.json varsa yeniden hesaplama ---
    if out is not None and (out / "metrics.json").exists():
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        return {"metrics": metrics, "decisions": [], "config": cfg, "resumed": True}

    seed = int(cfg.get("seed", 42))
    model_cfg = cfg["model"]
    exp_cfg = cfg.get("experiment", {})
    scenario = exp_cfg.get("scenario", "original")
    data_name = cfg.get("data", {}).get("name", "batadal")
    device = cfg.get("device", "auto")  # config/device.yaml: auto → CUDA varsa GPU

    if dataset is None:
        dataset = _load_dataset(cfg)

    frame = dataset.frame.reset_index(drop=True)
    X = frame[dataset.feature_columns].to_numpy(dtype=float)
    y = frame[dataset.label_column].to_numpy(dtype=int)
    src = (frame["source_file"].to_numpy()
           if "source_file" in frame.columns else np.array(["f0"] * len(frame)))

    train_idx, valid_idx, test_idx = _make_split(data_name, y, src, exp_cfg, seed)

    # normalize (yalnız train'de fit)
    normalizer = Normalizer().fit(X[train_idx])
    Xn = normalizer.transform(X)

    # senaryo: gürültü → normalize SONRASI, test setine
    if scenario == "noise":
        sigma_ratio = float(exp_cfg.get("sigma_ratio", 0.10))
        train_std = Xn[train_idx].std(axis=0)
        Xn = Xn.copy()
        Xn[test_idx] = add_gaussian_noise(Xn[test_idx], sigma_ratio, train_std, seed=seed)

    if model_cfg["name"] == "automata":
        metrics, y_true, y_pred, idx_used, src_used, decisions = _run_automata(
            Xn, y, src, train_idx, test_idx, model_cfg, exp_cfg, scenario)
    else:
        metrics, y_true, y_pred, idx_used, src_used = _run_dl(
            Xn, y, src, train_idx, valid_idx, test_idx, model_cfg, seed, device=device)
        decisions = []

    preds = predictions_frame(src_used, idx_used, y_true, y_pred)
    result = {"metrics": metrics, "decisions": decisions, "config": cfg, "resumed": False}

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        save_predictions(preds, out / "predictions.parquet")
        if decisions:
            with open(out / "decisions.jsonl", "w", encoding="utf-8") as f:
                for record in decisions:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return result


try:  # Hydra @main yalnız script olarak çalışınca tetiklenir; import'u zorunlu kılmaz.
    import hydra

    @hydra.main(version_base=None, config_path="../../config", config_name="config")
    def main(cfg) -> None:  # pragma: no cover
        from hydra.core.hydra_config import HydraConfig
        run_single(cfg, output_dir=Path(HydraConfig.get().runtime.output_dir))
except Exception:  # pragma: no cover
    pass


if __name__ == "__main__":  # pragma: no cover
    main()
