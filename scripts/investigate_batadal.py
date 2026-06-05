"""BATADAL'da DL F1=0 neden? — ayrılabilirlik / genelleme araştırması (FAZ 6).

Soru: BATADAL'da modeller (DL ve RF) F1=0 veriyor. Bu bir pipeline bug'ı mı, veri
mi rastgele, yoksa gerçek bir genelleme sınırı mı?

Yöntem (model-agnostik kanıt): RandomForest ile sample-level ayrılabilirlik testleri +
train/test saldırı imzası karşılaştırması. Sonuç (bkz. docs/DECISIONS.md / HATA-006):
  - train->test F1≈0  ama  test-içi 5-fold CV F1≈0.82 → sinyal VAR, transfer YOK.
  - train-saldırı vs test-saldırı cosine ≈ 0 → farklı saldırı tipleri (zero-day doğası).
Yani bug yok; supervised model train'de görmediği saldırı tipine genelleyemiyor.

Çalıştırma: python scripts/investigate_batadal.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.data.batadal_loader import load_batadal
from src.data.preprocessing import Normalizer


def _rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=0, n_jobs=-1)


def _f1(clf, Xtr, ytr, Xte, yte):
    if ytr.sum() == 0:
        return float("nan")
    clf.fit(Xtr, ytr)
    return f1_score(yte, clf.predict(Xte), zero_division=0)


def main() -> None:
    ds = load_batadal(Path("data/batadal"), OmegaConf.load("config/data/batadal.yaml"))
    fr = ds.frame.reset_index(drop=True)
    X = fr[ds.feature_columns].to_numpy(float)
    y = fr[ds.label_column].to_numpy(int)
    n = len(y)
    ntr, nva = int(round(n * 0.6)), int(round(n * 0.2))
    tr, va, te = np.arange(0, ntr), np.arange(ntr, ntr + nva), np.arange(ntr + nva, n)

    print("=== Saldiri dagilimi (zaman sirali split) ===")
    for name, idx in [("TRAIN", tr), ("VALID", va), ("TEST", te)]:
        yy = y[idx]
        print(f"  {name:6s} n={len(idx):4d}  saldiri={int(yy.sum()):3d} ({yy.mean()*100:.1f}%)")

    Xn = Normalizer().fit(X[tr]).transform(X)
    print("\n=== Dagilim kaymasi ===")
    print(f"  TEST ozellik ort. |mean| (train-fit, 0 beklenir): {np.abs(Xn[te].mean(0)).mean():.3f}")

    print("\n=== Ayrilabilirlik (RandomForest, sample-level) ===")
    print(f"  (a) train -> test  (gercek):      F1={_f1(_rf(), Xn[tr], y[tr], Xn[te], y[te]):.3f}")
    print(f"  (b) train -> valid:               F1={_f1(_rf(), Xn[tr], y[tr], Xn[va], y[va]):.3f}")
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    f1s = [_f1(_rf(), Xn[te][a], y[te][a], Xn[te][b], y[te][b]) for a, b in skf.split(Xn[te], y[te])]
    print(f"  (c) TEST-ici 5-fold CV (sinyal):  F1={np.nanmean(f1s):.3f} (+/-{np.nanstd(f1s):.3f})")

    print("\n=== Saldiri imzasi (normalize ortalama ozellik vektoru) ===")
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    a_tr, a_te = Xn[tr][y[tr] == 1].mean(0), Xn[te][y[te] == 1].mean(0)
    print(f"  train-saldiri vs test-saldiri cosine: {cos(a_tr, a_te):.3f}  (~0 => farkli saldiri tipleri)")

    print("\nSonuc: sinyal var (c yuksek) ama train->test transfer yok (a~0) ve imzalar dik")
    print("=> bug degil; supervised model yeni saldiri tipine genelleyemiyor (zero-day).")


if __name__ == "__main__":
    main()
