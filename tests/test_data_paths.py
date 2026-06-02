"""FAZ 0 — Veri yolu doğrulama testleri (fail-fast).

SKAB ve BATADAL verileri repoya commit'lenmez (`.gitignore`'da). Bu testler verinin
yerel olarak doğru yerleştirildiğini erken ve net bir hata mesajıyla doğrular.
Beklentiler `config/data/*.yaml`'dan okunur — hard-coding yok (bkz. docs/mimari-ilkeleri.md).

Veri yoksa testler KASITLI olarak başarısız olur ve indirme talimatına yönlendirir
(bkz. README "Veri Kurulumu" veya `python scripts/download_data.py`).
"""
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DATA_DIR = REPO_ROOT / "config" / "data"
# config/config.yaml -> paths.data_root: data (repo köküne göreli sabit konvansiyon).
DATA_ROOT = REPO_ROOT / "data"

_HINT = (
    "Veri eksik. İndirmek için: `python scripts/download_data.py` "
    "(ayrıntı: README → 'Veri Kurulumu')."
)


def _load_data_cfg(filename: str) -> dict:
    with open(CONFIG_DATA_DIR / filename, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_data_root_exists():
    assert DATA_ROOT.is_dir(), f"'{DATA_ROOT}' klasörü yok. {_HINT}"


def test_skab_groups_present_with_min_files():
    cfg = _load_data_cfg("skab.yaml")
    skab_root = DATA_ROOT / "skab"
    assert skab_root.is_dir(), f"SKAB klasörü yok: '{skab_root}'. {_HINT}"

    file_glob = cfg.get("file_glob", "*.csv")
    min_files = cfg.get("expected_min_files_per_group", 1)
    for group in cfg["expected_groups"]:
        group_dir = skab_root / group
        assert group_dir.is_dir(), f"SKAB grubu eksik: '{group_dir}'. {_HINT}"
        n_csv = len(list(group_dir.glob(file_glob)))
        assert n_csv >= min_files, (
            f"'{group_dir}' içinde {n_csv} CSV bulundu, beklenen ≥ {min_files}. {_HINT}"
        )


def test_batadal_training_file_present():
    cfg = _load_data_cfg("batadal.yaml")
    batadal_root = DATA_ROOT / "batadal"
    assert batadal_root.is_dir(), f"BATADAL klasörü yok: '{batadal_root}'. {_HINT}"

    for fname in cfg["expected_files"]:
        fpath = batadal_root / fname
        assert fpath.is_file(), f"BATADAL dosyası eksik: '{fpath}'. {_HINT}"
