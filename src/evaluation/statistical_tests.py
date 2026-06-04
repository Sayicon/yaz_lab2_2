"""İstatistiksel anlamlılık testleri (Wilcoxon, McNemar).

- `wilcoxon_test`: eşleştirilmiş (paired) iki örneklem — model-vs-model F1'leri (seed/fold
  boyunca). scipy.stats.wilcoxon sarmalayıcı.
- `mcnemar_test`: prediction-level anlaşmazlık (2x2 contingency). `exact=True` →
  binom testi (küçük örnek sağlam); `exact=False` → süreklilik düzeltmeli ki-kare.
  Sadece tek temiz split olan BATADAL test setinde anlamlı.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import binomtest, chi2, wilcoxon


def wilcoxon_test(x: Sequence[float], y: Optional[Sequence[float]] = None, **kwargs) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank → {statistic, p_value}."""
    res = wilcoxon(x, y, **kwargs) if y is not None else wilcoxon(x, **kwargs)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def mcnemar_test(table, *, exact: bool = True, correction: bool = True) -> Dict[str, float]:
    """McNemar testi. table = [[n00, n01], [n10, n11]] (b=n01, c=n10 discordant)."""
    t = np.asarray(table)
    b = int(t[0, 1])
    c = int(t[1, 0])
    n = b + c

    if n == 0:
        return {"statistic": 0.0, "p_value": 1.0, "b": b, "c": c}

    if exact:
        statistic = float(min(b, c))
        p_value = float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    else:
        diff = abs(b - c) - (1 if correction else 0)
        diff = max(diff, 0)
        statistic = float(diff ** 2 / n)
        p_value = float(chi2.sf(statistic, 1))

    return {"statistic": statistic, "p_value": p_value, "b": b, "c": c}
