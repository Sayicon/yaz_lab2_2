"""Unseen pattern eşleme — Levenshtein + deterministik tie-break (PDF'de zorunlu).

Test sırasında sözlükte (train'de görülen pattern'lar) bulunmayan bir pattern,
en yakın bilinen pattern'a edit-distance ile eşlenir. Eşit mesafede **alfabetik ilk**
aday seçilir; sözlük içeride sıralandığından sonuç girdi sırasından ve Python
session'ından bağımsızdır (determinizm). Bkz. docs/kritik-tasarim-kararlari.md.
"""
from __future__ import annotations

from typing import Sequence

import Levenshtein


def map_to_nearest(unknown_pattern: str, known: Sequence[str], metric: str = "levenshtein") -> str:
    """`unknown_pattern`'ı `known` içindeki en yakın pattern'a eşler.

    Eşit mesafede alfabetik ilk eleman döner (deterministik). Boş `known` → ValueError.
    """
    if metric != "levenshtein":
        raise ValueError(f"Desteklenmeyen metric: {metric!r} (yalnızca 'levenshtein').")
    known_sorted = sorted(known)
    if not known_sorted:
        raise ValueError("Boş sözlük: eşlenecek bilinen pattern yok.")

    best: str | None = None
    best_distance: int | None = None
    for candidate in known_sorted:  # artan alfabetik → tie'da ilk seçilir
        distance = Levenshtein.distance(unknown_pattern, candidate)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best = candidate
            if best_distance == 0:
                break  # tam eşleşme: daha iyisi olamaz
    return best
