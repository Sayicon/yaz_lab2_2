"""Lokal baseline sanity koşusu (FAZ 6 — 1 seed × küçük matris, gerçek veri).

Amaç: tam pipeline + analiz katmanının gerçek SKAB/BATADAL üzerinde uçtan uca
çalıştığını göstermek ve örnek baseline çıktıları üretmek. Tam 5-seed matris Colab'da
(Efe) koşulur; burada DL küçük epoch ile hızlı sanity yapılır.

Çıktılar:
  results/tables/baseline_f1.csv, baseline_full_metrics.csv, natural_unseen_rate.csv,
  results/tables/mcnemar_automata_vs_lstm.csv
  results/figures/confusion_*.png, pr_automata_*.png, roc_automata_*.png

Çalıştırma: python scripts/run_baseline_sanity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo kökünü path'e ekle

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.batadal_loader import load_batadal
from src.data.skab_loader import load_skab
from src.evaluation.plots import plot_confusion_matrix, plot_pr_curve, plot_roc_curve
from src.experiments.baseline import (
    build_baseline_tables,
    mcnemar_between_predictions,
    model_pair_wilcoxon,
    natural_unseen_rate_report,
    records_from_matrix_results,
    write_baseline_outputs,
)
from src.experiments.run_single import run_single

SEED = 42
DL_EPOCHS = 4  # sanity için küçük (Colab full run'da config'ten 50)
TABLES = Path("results/tables")
FIGS = Path("results/figures")


def _model_cfg(name: str) -> dict:
    base = OmegaConf.to_container(OmegaConf.load(f"config/model/{name}.yaml"), resolve=True)
    if name != "automata":
        base["epochs"] = DL_EPOCHS
        base["hidden_size"] = base.get("hidden_size", 32)
    return base


def _cfg(data_name: str, model_name: str, scenario: str) -> dict:
    return {
        "seed": SEED,
        "data": {"name": data_name},
        "model": _model_cfg(model_name),
        "experiment": {
            "scenario": scenario, "skab_n_splits": 5, "fold": 0,
            "batadal_split": [0.6, 0.2, 0.2], "sigma_ratio": 0.10,
            "synthetic_corruption_rate": 0.2,
        },
    }


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    out_root = Path("outputs/baseline_sanity")

    datasets = {
        "skab": load_skab(Path("data/skab"), OmegaConf.load("config/data/skab.yaml")),
        "batadal": load_batadal(Path("data/batadal"), OmegaConf.load("config/data/batadal.yaml")),
    }

    # Küçük matris: tüm modeller BATADAL'da (küçük, hızlı) 3 senaryo;
    # automata ayrıca SKAB'da 3 senaryo. DL SKAB original ile bir smoke.
    plan = []
    for scn in ("original", "noise", "unseen"):
        for m in ("automata", "lstm", "cnn1d", "gru"):
            plan.append(("batadal", m, scn))
        plan.append(("skab", "automata", scn))
    plan.append(("skab", "lstm", "original"))

    results = []
    for data_name, model_name, scenario in plan:
        run_dir = out_root / f"{data_name}_{model_name}_{scenario}_seed{SEED}"
        print(f"  - {data_name} / {model_name} / {scenario}")
        res = run_single(_cfg(data_name, model_name, scenario),
                         output_dir=run_dir, dataset=datasets[data_name])
        res["run_dir"] = str(run_dir)
        results.append(res)

    # --- baseline tabloları ---
    records = records_from_matrix_results(results)
    paths = write_baseline_outputs(records, TABLES)
    print("Tablolar:", {k: str(v) for k, v in paths.items()})

    # --- doğal unseen rate raporu ---
    unseen_rep = natural_unseen_rate_report(records)
    unseen_rep.to_csv(TABLES / "natural_unseen_rate.csv", index=False)

    # --- confusion matrix (her run) + automata PR/ROC ---
    for res in results:
        cfg = res["config"]
        dn, mn, scn = cfg["data"]["name"], cfg["model"]["name"], cfg["experiment"]["scenario"]
        preds = pd.read_parquet(Path(res["run_dir"]) / "predictions.parquet")
        tag = f"{dn}_{mn}_{scn}"
        plot_confusion_matrix(preds["y_true"], preds["y_pred"],
                              title=f"{dn} · {mn} · {scn}",
                              save_path=FIGS / f"confusion_{tag}.png")
        # automata için sürekli skor (decision trace log-prob) → PR/ROC
        if mn == "automata" and res["decisions"]:
            scores = np.array([-d["log_probability"] for d in res["decisions"]])  # yüksek = anomali
            y_true = preds["y_true"].to_numpy()
            if len(scores) == len(y_true) and y_true.max() > 0:
                plot_pr_curve(y_true, scores, title=f"PR · {tag}",
                              save_path=FIGS / f"pr_{tag}.png")
                plot_roc_curve(y_true, scores, title=f"ROC · {tag}",
                               save_path=FIGS / f"roc_{tag}.png")

    # --- McNemar: automata vs lstm (BATADAL original) ---
    def _pred(dn, mn, scn):
        d = out_root / f"{dn}_{mn}_{scn}_seed{SEED}" / "predictions.parquet"
        return pd.read_parquet(d) if d.exists() else None

    pa, pl = _pred("batadal", "automata", "original"), _pred("batadal", "lstm", "original")
    if pa is not None and pl is not None:
        mc = mcnemar_between_predictions(pa, pl)
        pd.DataFrame([mc]).to_csv(TABLES / "mcnemar_automata_vs_lstm.csv", index=False)
        print("McNemar (automata vs lstm, BATADAL):", mc)

    # --- Wilcoxon (1 seed → demonstrasyon; full çok-seed Colab'da) ---
    wil = model_pair_wilcoxon(records, metric="f1")
    pd.DataFrame(wil).to_csv(TABLES / "wilcoxon_model_pairs.csv", index=False)

    print("Sanity tamamlandı.")


if __name__ == "__main__":
    main()
