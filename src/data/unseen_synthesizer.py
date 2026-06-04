"""Sentetik unseen pattern üretimi (Risk #5, Yorum B — stress-test).

Test pattern'larının `corruption_rate` oranında karakteri, alfabeden **farklı** bir
sembolle değiştirilir → sözlükte olmayan ("unseen") pattern'lar üretir. Seed ile
deterministik; uzunluk korunur. Doğal unseen (ekstra üretim yok) ile birlikte raporlanır.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def synthesize_unseen(
    patterns,
    corruption_rate: float = 0.2,
    *,
    seed: Optional[int] = None,
    alphabet: Optional[Sequence[str]] = None,
) -> List[str]:
    """Pattern listesini bozarak unseen stress-test pattern'ları üretir.

    Args:
        patterns: pattern string listesi (veya `.patterns` alanı olan PatternStream).
        corruption_rate: her pattern'da değiştirilecek karakter oranı (0 → kimlik).
        seed: tekrarlanabilirlik.
        alphabet: kullanılacak semboller; verilmezse pattern'lardan çıkarılır.
    """
    pats = list(getattr(patterns, "patterns", patterns))
    rng = np.random.default_rng(seed)
    if alphabet is None:
        alphabet = sorted(set("".join(pats)))
    else:
        alphabet = list(alphabet)

    out: List[str] = []
    for pattern in pats:
        chars = list(pattern)
        length = len(chars)
        k = int(round(corruption_rate * length))
        if k > 0 and length > 0:
            positions = rng.choice(length, size=min(k, length), replace=False)
            for pos in positions:
                original = chars[pos]
                alternatives = [s for s in alphabet if s != original]
                if alternatives:
                    chars[pos] = alternatives[int(rng.integers(0, len(alternatives)))]
        out.append("".join(chars))
    return out
