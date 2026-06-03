"""BATADAL loader — yalnızca "Training Dataset 2" (BATADAL_dataset04.csv).

Gerçek BATADAL dağıtımında sütun adlarının başında boşluk vardır (` ATT_FLAG`);
loader bunları strip eder. Etiket `ATT_FLAG` → binary: `attack_value` (1) → 1,
diğer (özellikle -999 = etiketsiz) → 0 (bkz. DECISIONS #2, FAZ 0 EDA). Zaman ve
etiket sütunları modele girmez. NaN config'teki `nan_policy` (ffill) ile temizlenir.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from .dataset import LoadedDataset
from .preprocessing import apply_nan_policy


def load_batadal(root, config: Mapping) -> LoadedDataset:
    """BATADAL Training Dataset 2'yi yükle (zaman sıralı — split FAZ 1 splits.py).

    Args:
        root: training dosyasını içeren dizin (genelde data/batadal).
        config: config/data/batadal.yaml ile aynı anahtarlar (training_file,
            label_column, exclude_columns, nan_policy, sep, attack_value).
    """
    root = Path(root)
    training_file = config["training_file"]
    label_column = config["label_column"]
    exclude_columns = set(config["exclude_columns"])
    nan_policy = config.get("nan_policy", "ffill")
    sep = config.get("sep", ",")
    skipinitialspace = config.get("skipinitialspace", True)
    attack_value = config.get("attack_value", 1)

    path = root / training_file
    if not path.is_file():
        raise FileNotFoundError(
            f"BATADAL training dosyası yok: {path}. "
            "Veri indirme: python scripts/download_data.py download"
        )

    frame = pd.read_csv(path, sep=sep, skipinitialspace=skipinitialspace)
    frame.columns = frame.columns.str.strip()  # ' ATT_FLAG' → 'ATT_FLAG'

    if label_column not in frame.columns:
        raise KeyError(
            f"BATADAL etiket sütunu {label_column!r} bulunamadı. "
            f"Mevcut sütunlar: {list(frame.columns)}"
        )

    feature_columns = [c for c in frame.columns if c not in exclude_columns]
    frame = apply_nan_policy(frame, feature_columns, nan_policy)
    # ATT_FLAG → binary: saldırı (attack_value) = 1, diğer (-999 dahil) = 0.
    frame[label_column] = (frame[label_column] == attack_value).astype(int)

    return LoadedDataset(frame=frame, feature_columns=feature_columns, label_column=label_column)
