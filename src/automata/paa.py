"""PAA (Piecewise Aggregate Approximation) — tek boyutlu sinyal sarmalayıcı.

pyts'in `PiecewiseAggregateApproximation`'ını 1D seri için sarar. Otomata
pipeline'ında varsayılan `output_size=None`: her örnek bir segment olur (identity),
böylece SAX her sample'a bir sembol verir ve `window_size` pattern uzunluğunu belirler
(bkz. config/model/automata.yaml). İstenirse seri daha az segmente indirgenebilir.
"""
from __future__ import annotations

import numpy as np
from pyts.approximation import PiecewiseAggregateApproximation


class PAA:
    """1D seriyi `output_size` segment ortalamasına indirger (None → identity)."""

    def __init__(self, output_size: int | None = None) -> None:
        self.output_size = output_size

    def transform(self, series) -> np.ndarray:
        x = np.asarray(series, dtype=float).reshape(1, -1)
        n = x.shape[1]
        if self.output_size is None or self.output_size >= n:
            return x.ravel()  # her örnek bir segment → indirgeme yok
        paa = PiecewiseAggregateApproximation(window_size=None, output_size=self.output_size)
        return paa.transform(x).ravel()
