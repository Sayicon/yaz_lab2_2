#!/usr/bin/env python
"""Minimal Hydra sağlık kontrolü (FAZ 0).

Amaç: Hydra'nın config'i compose edip CLI override'larını uyguladığını erkenden
doğrulamak (Hydra öğrenme eğrisi riskini baştan ele). Tıkanırsa fallback: pure
argparse + YAML (bkz. AGENTS.md FAZ 0).

Çalıştırma:
    python scripts/hydra_sanity.py
    python scripts/hydra_sanity.py model=lstm seed=123          # override
    python scripts/hydra_sanity.py data=batadal experiment=noise
"""
import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg: DictConfig) -> None:
    print("=" * 60)
    print("Compose edilmiş config:")
    print(OmegaConf.to_yaml(cfg))
    print("=" * 60)
    print(f"data       = {cfg.data.name}")
    print(f"model      = {cfg.model.name}")
    print(f"experiment = {cfg.experiment.name}")
    print(f"device     = {cfg.device}")
    print(f"seed       = {cfg.seed}")
    print("Hydra saglik kontrolu BASARILI [OK]")


if __name__ == "__main__":
    main()
