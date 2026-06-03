"""Yüklenen veri seti için ortak konteyner.

SKAB ve BATADAL loader'ları aynı arayüzü döndürür: temizlenmiş `frame`,
modele girecek `feature_columns` ve `label_column`. `X`/`y` özellikleri model
girdisini ve binary etiketi verir. Metadata sütunları (datetime, source_file …)
`frame`'de tutulur ama `feature_columns`'a dahil edilmez.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd


@dataclass
class LoadedDataset:
    frame: pd.DataFrame          # temizlenmiş tam tablo (metadata + etiket dahil)
    feature_columns: List[str]   # yalnızca sensör sütunları (model girdisi)
    label_column: str            # binary etiket sütununun adı

    @property
    def X(self) -> pd.DataFrame:
        """Model girdisi: yalnızca sensör sütunları."""
        return self.frame[self.feature_columns]

    @property
    def y(self) -> pd.Series:
        """Binary etiket (0/1)."""
        return self.frame[self.label_column]
