"""FAZ 1 — SKAB ve BATADAL loader testleri.

Testler gerçek indirilen veriye bağımlı değildir: her test kendi geçici CSV
fixture'ını üretir (hızlı + tekrarlanabilir + CI uyumlu). Beklenen davranış
`config/data/*.yaml` ile aynı anahtarları kullanan config dict'leriyle sürülür
(hard-coding yok — bkz. docs/mimari-ilkeleri.md).
"""
import numpy as np
import pandas as pd
import pytest

from src.data.skab_loader import load_skab
from src.data.batadal_loader import load_batadal

# config/data/skab.yaml ile aynı anahtarlar (sep + attack_value FAZ 1'de eklendi).
SKAB_CFG = {
    "groups": ["valve1", "valve2"],
    "label_column": "anomaly",
    "exclude_columns": ["datetime", "anomaly", "changepoint", "source_group", "source_file"],
    "nan_policy": "drop",
    "file_glob": "*.csv",
    "sep": ";",
}

# config/data/batadal.yaml ile aynı anahtarlar.
BATADAL_CFG = {
    "training_file": "BATADAL_dataset04.csv",
    "label_column": "ATT_FLAG",
    "exclude_columns": ["DATETIME", "ATT_FLAG"],
    "nan_policy": "ffill",
    "attack_value": 1,
    "sep": ",",
    "skipinitialspace": True,
}


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def skab_root(tmp_path):
    """valve1 (2 dosya) + valve2 (1 dosya). Bir sensörde NaN, bir sensörde inf var."""
    root = tmp_path / "skab"
    _write(root / "valve1" / "0.csv",
           "datetime;Accelerometer1RMS;Pressure;Volume Flow RateRMS;anomaly;changepoint\n"
           "2020-03-01 12:00:00;0.02;0.50;30.1;0;0\n"
           "2020-03-01 12:00:01;0.03;0.51;30.2;0;0\n"
           "2020-03-01 12:00:02;;0.52;30.3;1;1\n"        # NaN sensör → drop
           "2020-03-01 12:00:03;0.05;inf;30.4;1;0\n"      # inf sensör → drop
           "2020-03-01 12:00:04;0.06;0.54;30.5;1;0\n")
    _write(root / "valve1" / "1.csv",
           "datetime;Accelerometer1RMS;Pressure;Volume Flow RateRMS;anomaly;changepoint\n"
           "2020-03-02 09:00:00;0.10;0.60;31.0;0;0\n"
           "2020-03-02 09:00:01;0.11;0.61;31.1;0;0\n")
    _write(root / "valve2" / "0.csv",
           "datetime;Accelerometer1RMS;Pressure;Volume Flow RateRMS;anomaly;changepoint\n"
           "2020-04-01 08:00:00;0.20;0.70;32.0;1;0\n"
           "2020-04-01 08:00:01;0.21;0.71;32.1;0;0\n")
    return root


@pytest.fixture
def batadal_root(tmp_path):
    """Sadece dataset04 yüklenmeli. Sütun adlarında baştaki boşluk (gerçek BATADAL
    kuirki) loader tarafından strip edilir. ATT_FLAG: -999 (etiketsiz→normal) ve 1."""
    root = tmp_path / "batadal"
    _write(root / "BATADAL_dataset04.csv",
           "DATETIME, L_T1, F_PU1, ATT_FLAG\n"
           "01/07/14 00, 3.5, 1.1, -999\n"
           "01/07/14 01, 3.6, , -999\n"      # F_PU1 NaN → ffill
           "01/07/14 02, 3.7, 1.3, 1\n"
           "01/07/14 03, 3.8, 1.4, 1\n"
           "01/07/14 04, 3.9, 1.5, -999\n")
    # Aldatıcı ek dosya: yüklenMEmeli (yalnız Training Dataset 2 hedefi).
    _write(root / "BATADAL_dataset03.csv",
           "DATETIME, L_T1, F_PU1, ATT_FLAG\n"
           "01/01/14 00, 9.9, 9.9, 1\n")
    return root


# --------------------------------------------------------------------- SKAB
def test_skab_source_metadata_and_binary_label(skab_root):
    ds = load_skab(skab_root, SKAB_CFG)
    assert set(ds.frame["source_group"].unique()) == {"valve1", "valve2"}
    assert ds.frame["source_file"].notna().all()
    # source_file benzersiz olmalı: "grup/dosya" formatı (farklı gruplarda 0.csv çakışmasın).
    assert ds.frame["source_file"].str.contains("/").all()
    assert set(pd.unique(ds.y)) <= {0, 1}


def test_skab_excludes_metadata_from_features(skab_root):
    ds = load_skab(skab_root, SKAB_CFG)
    for forbidden in ["datetime", "anomaly", "changepoint", "source_group", "source_file"]:
        assert forbidden not in ds.feature_columns
    assert ds.feature_columns == ["Accelerometer1RMS", "Pressure", "Volume Flow RateRMS"]


def test_skab_no_nan_inf_in_sensors(skab_root):
    ds = load_skab(skab_root, SKAB_CFG)
    X = ds.X.to_numpy(dtype=float)
    assert not np.isnan(X).any()
    assert not np.isinf(X).any()
    # valve1/0.csv: 5 satır, 2'si (NaN+inf) düşer → 3; +valve1/1 (2) +valve2/0 (2) = 7
    assert len(ds.frame) == 7


# --------------------------------------------------------------------- BATADAL
def test_batadal_loads_only_training_file(batadal_root):
    ds = load_batadal(batadal_root, BATADAL_CFG)
    assert len(ds.frame) == 5  # dataset03 yüklenmedi


def test_batadal_excludes_time_and_label_from_features(batadal_root):
    ds = load_batadal(batadal_root, BATADAL_CFG)
    assert "DATETIME" not in ds.feature_columns
    assert "ATT_FLAG" not in ds.feature_columns
    assert ds.feature_columns == ["L_T1", "F_PU1"]


def test_batadal_label_binary_minus999_as_normal(batadal_root):
    ds = load_batadal(batadal_root, BATADAL_CFG)
    assert set(pd.unique(ds.y)) <= {0, 1}
    assert int(ds.y.sum()) == 2  # -999→0, 1→1 : 5 satırda 2 saldırı


def test_batadal_no_nan_in_sensors_after_ffill(batadal_root):
    ds = load_batadal(batadal_root, BATADAL_CFG)
    X = ds.X.to_numpy(dtype=float)
    assert not np.isnan(X).any()
    assert not np.isinf(X).any()
    assert len(ds.frame) == 5  # ffill: satır düşmedi
