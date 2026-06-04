"""Örnek karar çıktısı üretici.

Fit edilmiş bir AutomatonClassifier üzerinden 5 kategoride örnek seçer:
  2 seen-normal, 2 seen-anomaly, 1 unseen
ve `results/decisions_samples/` altına JSON olarak kaydeder.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

from src.automata.classifier import AutomatonClassifier
from src.explainability.decision_trace import trace


def generate_samples(
    clf: AutomatonClassifier,
    series_1d,
    source_file,
    out_dir: Path,
) -> None:
    """5 örnek kaydı üretip out_dir altına JSON olarak yazar."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = trace(series_1d, source_file, clf)

    seen_normal   = [r for r in records if r["status"] == "seen"   and r["decision"] == 0]
    seen_anomaly  = [r for r in records if r["status"] == "seen"   and r["decision"] == 1]
    unseen        = [r for r in records if r["status"] == "unseen"]

    samples: List[Dict[str, Any]] = []
    samples += seen_normal[:2]
    samples += seen_anomaly[:2]
    samples += unseen[:1]

    # Yeterli örnek yoksa mevcut olanlarla doldur
    while len(samples) < 5 and records:
        samples.append(records[len(samples) % len(records)])

    for i, rec in enumerate(samples[:5]):
        fname = out_dir / f"sample_{i+1:02d}.json"
        with open(fname, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
