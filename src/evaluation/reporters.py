"""Sonuç raporlama — CSV (mean ± std), Markdown tablo, prediction parquet'leri.

Predictions `(source_file, row_index)` ile indekslenir → McNemar için modeller arası
sample alignment garantili. Aggregation seed/fold boyunca mean ± std verir.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def metrics_records_to_frame(records: Iterable[dict]) -> pd.DataFrame:
    """Run kayıtlarını ({model, dataset, scenario, seed, metric'ler}) DataFrame'e çevirir."""
    return pd.DataFrame(list(records))


def aggregate_mean_std(df: pd.DataFrame, group_cols: Sequence[str],
                       metric_cols: Sequence[str]) -> pd.DataFrame:
    """Gruplara göre metriklerin mean ve std'sini hesaplar (ör. seed boyunca)."""
    agg = df.groupby(list(group_cols))[list(metric_cols)].agg(["mean", "std"])
    agg.columns = [f"{metric}_{stat}" for metric, stat in agg.columns]
    return agg.reset_index()


def to_markdown(df: pd.DataFrame) -> str:
    """DataFrame'i (tabulate bağımlılığı olmadan) Markdown tabloya çevirir."""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(map(str, cols)) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def predictions_frame(source_file, row_index, y_true, y_pred) -> pd.DataFrame:
    """(source_file, row_index, y_true, y_pred) indeksli prediction tablosu."""
    return pd.DataFrame({
        "source_file": np.asarray(source_file),
        "row_index": np.asarray(row_index, dtype=int),
        "y_true": np.asarray(y_true, dtype=int),
        "y_pred": np.asarray(y_pred, dtype=int),
    })


def save_predictions(df: pd.DataFrame, path) -> None:
    """Prediction'ları parquet olarak yazar (pyarrow)."""
    df.to_parquet(Path(path), index=False)


def save_table_csv(df: pd.DataFrame, path) -> None:
    df.to_csv(Path(path), index=False)
