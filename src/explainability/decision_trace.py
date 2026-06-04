"""Açıklanabilirlik — karar iz (decision trace) üretici.

Her sample için PDF'in zorunlu JSON formatında bir kayıt üretir:
  time_step       : örnek indeksi (0-tabanlı)
  state           : o adımda otomatanın bulunduğu pattern (window)
  pattern         : SAX string'i (= state ile aynı; PDF terminolojisi)
  status          : "seen" (train sözlüğünde var) | "unseen" (eşlendi)
  mapped_to       : unseen ise en yakın bilinen pattern, seen ise None
  probability     : geçiş olasılığı (linear, exp(log_prob))
  log_probability : log-space geçiş olasılığı (taşmasız)
  decision        : 0 (normal) | 1 (anomali)

İlk `window_size - 1` sample için bir önceki pencere henüz tamamlanmamış olduğundan
bu adımlara "önceki pencereye ait" bilgiler broadcast edilir (decision dahil); böylece
çıktı uzunluğu = girdi uzunluğu (DL ile aynı → McNemar uyumlu).
Bkz. docs/kritik-tasarim-kararlari.md (granülarite, log-space, unseen).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from src.automata.classifier import AutomatonClassifier
from src.automata.pattern_extractor import extract_patterns


def trace(
    series_1d,
    source_file,
    clf: AutomatonClassifier,
) -> List[Dict[str, Any]]:
    """Her sample için açıklanabilirlik kaydı üretir.

    Returns
    -------
    List[Dict]
        Uzunluk = len(series_1d). Her kayıt PDF zorunlu alanlarını + log_prob'u taşır.
    """
    if clf.transition_matrix is None:
        raise RuntimeError("trace() öncesi AutomatonClassifier.fit() çağrılmalı.")

    series_1d = np.asarray(series_1d, dtype=float).ravel()
    source_file = np.asarray(source_file)
    n = len(series_1d)
    w = clf.window_size

    symbols = clf.sax.transform(series_1d)
    stream = extract_patterns(symbols, source_file, w, clf.stride, clf.numerosity_reduction)
    patterns, starts, groups = stream.patterns, stream.starts, stream.groups

    # Her pencere için kayıt oluştur
    window_records: List[Dict[str, Any]] = []
    for i in range(len(patterns)):
        raw = patterns[i]
        if raw in clf._known_set:
            status = "seen"
            mapped_to = None
            resolved = raw
        else:
            status = "unseen"
            resolved = clf._resolve(raw)
            mapped_to = resolved

        # log-prob: ilk pencere için önceki pencere yok → önceki = resolved (self-loop proxy)
        if i == 0 or groups[i] != groups[i - 1]:
            prev = resolved
        else:
            prev_raw = patterns[i - 1]
            prev = clf._resolve(prev_raw) if prev_raw not in clf._known_set else prev_raw

        log_prob = clf.transition_matrix.log_transition_prob(prev, resolved)
        prob = math.exp(log_prob)
        decision = 1 if log_prob < clf.threshold_ else 0

        window_records.append({
            "window_start": int(starts[i]),
            "pattern": raw,
            "state": resolved,
            "status": status,
            "mapped_to": mapped_to,
            "log_probability": log_prob,
            "probability": prob,
            "decision": decision,
        })

    # Sample-level broadcast: her sample en son kapatan pencereye ait kaydı alır
    sample_records: List[Dict[str, Any]] = [None] * n  # type: ignore[list-item]

    for wr in window_records:
        lo = wr["window_start"]
        hi = min(lo + w, n)
        for idx in range(lo, hi):
            # Sonraki pencere aynı sample'ı da kapsıyorsa üzerine yaz (en güncel karar)
            sample_records[idx] = wr

    # Hiç kapsanmamış sample'lar (örn. dosya kısa, pencere yok) için nötr kayıt
    _neutral = {
        "pattern": "",
        "state": "",
        "status": "seen",
        "mapped_to": None,
        "log_probability": 0.0,
        "probability": 1.0,
        "decision": 0,
    }
    for idx in range(n):
        if sample_records[idx] is None:
            sample_records[idx] = dict(_neutral)

    # time_step alanını ekle ve window_start'ı çıkar (şema dışı)
    result = []
    for idx, rec in enumerate(sample_records):
        out = {
            "time_step": idx,
            "state": rec["state"],
            "pattern": rec["pattern"],
            "status": rec["status"],
            "mapped_to": rec["mapped_to"],
            "probability": rec["probability"],
            "log_probability": rec["log_probability"],
            "decision": rec["decision"],
        }
        result.append(out)
    return result
