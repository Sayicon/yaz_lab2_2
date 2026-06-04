"""Deney matrisi koşucusu — model × seed × senaryo kombinasyonları.

Her kombinasyon ayrı bir output klasöründe çalışır (`{model}_{scenario}_seed{seed}`);
`run_single`'ın resume mantığı sayesinde yarıda kalan matris kaldığı yerden devam eder.
Programatik `run_matrix(...)` testler/scriptler için; Hydra multirun (`-m`) ise
komut satırından `run_single.py`'yi `model=...,... seed=...,... scenario=...` ile sürer.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import List, Optional, Sequence

from src.data.dataset import LoadedDataset
from src.experiments.run_single import _to_dict, run_single


def run_matrix(
    base_cfg,
    models: Sequence[str],
    seeds: Sequence[int],
    scenarios: Sequence[str],
    output_root,
    dataset: Optional[LoadedDataset] = None,
) -> List[dict]:
    """Tüm (model, scenario, seed) kombinasyonlarını koşar, sonuç listesi döndürür."""
    base = _to_dict(base_cfg)
    output_root = Path(output_root)
    results: List[dict] = []

    for model_name in models:
        for scenario in scenarios:
            for seed in seeds:
                cfg = copy.deepcopy(base)
                cfg["seed"] = seed
                cfg.setdefault("experiment", {})["scenario"] = scenario
                if cfg.get("model", {}).get("name") != model_name:
                    cfg["model"] = {"name": model_name}  # şablon eşleşmiyorsa varsayılanlar
                run_dir = output_root / f"{model_name}_{scenario}_seed{seed}"
                result = run_single(cfg, output_dir=run_dir, dataset=dataset)
                result["run_dir"] = str(run_dir)
                results.append(result)
    return results
