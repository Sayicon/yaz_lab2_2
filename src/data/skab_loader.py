"""SKAB loader — valve1 + valve2 klasörlerini birleştirir.

Her CSV `source_group` (valve1/valve2) ve `source_file` (grup/dosya — benzersiz)
metadata'sı ile etiketlenir. Sensör sütunları `exclude_columns` dışındaki tüm
sütunlardır; NaN/Inf config'teki `nan_policy` ile temizlenir. Zaman/etiket/metadata
sütunları modele ASLA girmez (PDF yasağı — bkz. config/data/skab.yaml).
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from .dataset import LoadedDataset
from .preprocessing import apply_nan_policy


def load_skab(root, config: Mapping) -> LoadedDataset:
    """SKAB veri setini yükle.

    Args:
        root: `valve1/`, `valve2/` alt klasörlerini içeren dizin (genelde data/skab).
        config: config/data/skab.yaml ile aynı anahtarlar (groups, label_column,
            exclude_columns, nan_policy, file_glob, sep).
    """
    root = Path(root)
    groups = list(config["groups"])
    label_column = config["label_column"]
    exclude_columns = set(config["exclude_columns"])
    nan_policy = config.get("nan_policy", "drop")
    file_glob = config.get("file_glob", "*.csv")
    sep = config.get("sep", ";")

    frames = []
    for group in groups:
        group_dir = root / group
        if not group_dir.is_dir():
            continue
        for csv_path in sorted(group_dir.glob(file_glob)):
            df = pd.read_csv(csv_path, sep=sep)
            df["source_group"] = group
            df["source_file"] = f"{group}/{csv_path.name}"  # benzersiz (grup farklı dosyalar)
            frames.append(df)

    if not frames:
        raise FileNotFoundError(
            f"SKAB CSV bulunamadı: {root} (gruplar={groups}, glob={file_glob!r}). "
            "Veri indirme: python scripts/download_data.py download"
        )

    frame = pd.concat(frames, ignore_index=True)
    feature_columns = [c for c in frame.columns if c not in exclude_columns]
    frame = apply_nan_policy(frame, feature_columns, nan_policy)
    frame[label_column] = frame[label_column].astype(int)

    return LoadedDataset(frame=frame, feature_columns=feature_columns, label_column=label_column)
