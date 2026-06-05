"""Otomata parametre sweep koşusu (FAZ 7 — gerçek SKAB + BATADAL).

window ∈ {3,4,5,6} × alphabet ∈ {3,4,5,6} × 2 veri seti × 3 seed (= 96 koşu, automata
CPU'da saniyeler). Üretir:
  results/tables/param_sweep_full.csv, param_sweep_f1.csv
  results/figures/sweep_f1_{dataset}.png, sweep_state_count_{dataset}.png,
                  sweep_transition_density_{dataset}.png
  results/figures/state_diagram_best.png   (en iyi F1 config'inin otomata state diyagramı)

Çalıştırma: python scripts/run_param_sweep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo kökünü path'e ekle

import pandas as pd
from omegaconf import OmegaConf

from src.data.batadal_loader import load_batadal
from src.data.skab_loader import load_skab
from src.experiments.param_sweep import (
    aggregate_sweep,
    fit_automata_combo,
    run_sweep,
    write_sweep_outputs,
)
from src.explainability.visualizer import plot_state_diagram

TABLES = Path("results/tables")
FIGS = Path("results/figures")


def main() -> None:
    sweep_cfg = OmegaConf.to_container(OmegaConf.load("config/experiment/param_sweep.yaml"),
                                       resolve=True)
    model_cfg = OmegaConf.to_container(OmegaConf.load("config/model/automata.yaml"), resolve=True)

    datasets = {
        "skab": load_skab(Path("data/skab"), OmegaConf.load("config/data/skab.yaml")),
        "batadal": load_batadal(Path("data/batadal"), OmegaConf.load("config/data/batadal.yaml")),
    }

    print(f"Sweep: {len(sweep_cfg['window_sizes'])}×{len(sweep_cfg['alphabet_sizes'])} "
          f"= {len(sweep_cfg['window_sizes']) * len(sweep_cfg['alphabet_sizes'])} kombinasyon "
          f"× {len(datasets)} veri × {len(sweep_cfg['sweep_seeds'])} seed")
    records = run_sweep(sweep_cfg, datasets=list(datasets), base_model_cfg=model_cfg,
                        dataset_map=datasets)

    paths = write_sweep_outputs(records, sweep_cfg, TABLES, FIGS)
    print("Yazılan tablolar/figürler:")
    for key, path in paths.items():
        print(f"  - {key}: {path}")

    # --- En iyi F1 config'i için state diagram ---
    agg = aggregate_sweep(records)
    best = agg.loc[agg["f1_mean"].idxmax()]
    print(f"En iyi F1: {best['f1_mean']:.4f} → {best['dataset']} "
          f"window={int(best['window_size'])} alphabet={int(best['alphabet_size'])}")

    exp_cfg = {"scenario": "original",
               "batadal_split": sweep_cfg.get("batadal_split", [0.6, 0.2, 0.2]),
               "skab_n_splits": sweep_cfg.get("skab_n_splits", 5), "fold": 0}
    clf, *_ = fit_automata_combo(datasets[best["dataset"]], best["dataset"],
                                 int(best["window_size"]), int(best["alphabet_size"]),
                                 seed=sweep_cfg["sweep_seeds"][0],
                                 exp_cfg=exp_cfg, base_model_cfg=model_cfg)
    plot_state_diagram(clf, top_n=20, save_path=FIGS / "state_diagram_best.png")
    print(f"State diagram → {FIGS / 'state_diagram_best.png'}")

    # Özet: dataset başına en iyi
    print("\nDataset başına en iyi config (F1):")
    for dataset in sorted(agg["dataset"].unique()):
        sub = agg[agg["dataset"] == dataset]
        row = sub.loc[sub["f1_mean"].idxmax()]
        print(f"  {dataset}: F1={row['f1_mean']:.4f} "
              f"(window={int(row['window_size'])}, alphabet={int(row['alphabet_size'])}, "
              f"states≈{row['state_count_mean']:.0f}, density={row['transition_density_mean']:.3f})")
    print("Sweep tamamlandı.")


if __name__ == "__main__":
    main()
