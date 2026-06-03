"""SAX sembol akışından window'lu pattern stream üretimi.

Her pattern, `window_size` ardışık sembolün birleştirilmiş string'idir (otomatada
bir "state"). Pencereler `source_file` sınırını **aşmaz** — farklı CSV'lerin
birleşim noktasında yapay pattern üretilmez (bkz. docs/kritik-tasarim-kararlari.md).
Numerosity reduction (default False) ardışık aynı pattern'ları tek'e indirir; kapalı
tutmak time alignment'ı (sample ↔ window hizası) korur.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class PatternStream:
    patterns: List[str]   # her pencerenin SAX kelimesi (uzunluk = window_size)
    starts: np.ndarray    # her pattern'ın başladığı satır (sample) indeksi
    groups: np.ndarray    # her pattern'ın ait olduğu source_file (geçiş sınırı)


def extract_patterns(
    symbols: Sequence,
    source_file: Sequence,
    window_size: int,
    stride: int = 1,
    numerosity_reduction: bool = False,
) -> PatternStream:
    """Sembol dizisinden `source_file` sınırına saygılı window'lu pattern stream üretir."""
    symbols = np.asarray(symbols)
    source_file = np.asarray(source_file)
    n = len(symbols)
    w = int(window_size)
    s = int(stride)

    patterns: List[str] = []
    starts: List[int] = []
    groups: List = []

    lo = 0
    while lo < n:
        # [lo, hi): tek source_file'a ait ardışık blok
        hi = lo + 1
        while hi < n and source_file[hi] == source_file[lo]:
            hi += 1

        prev_emitted = None  # numerosity reduction grup başında sıfırlanır
        start = lo
        while start + w <= hi:
            word = "".join(symbols[start:start + w])
            if numerosity_reduction and word == prev_emitted:
                pass  # ardışık tekrar → atla (yalnızca reduction açıkken)
            else:
                patterns.append(word)
                starts.append(start)
                groups.append(source_file[lo])
                prev_emitted = word
            start += s
        lo = hi

    return PatternStream(
        patterns=patterns,
        starts=np.asarray(starts, dtype=int),
        groups=np.asarray(groups),
    )
