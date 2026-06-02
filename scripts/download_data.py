#!/usr/bin/env python
"""SKAB + BATADAL veri indirme ve SHA256 bütünlük kontrol script'i.

Veriler repoya commit'lenmez (`.gitignore`'da `data/`). Bu script üç işi yapar:

    download   SKAB (valve1+valve2) ve BATADAL (Training Dataset 2) verisini indirir.
    manifest   data/ altındaki dosyaların SHA256'larını hesaplayıp CHECKSUMS dosyasına yazar.
    verify     Mevcut dosyaları CHECKSUMS dosyasındaki hash'lerle karşılaştırır (bütünlük).

Kullanım:
    python scripts/download_data.py download
    python scripts/download_data.py manifest      # ilk indirmeden sonra hash'leri kaydet
    python scripts/download_data.py verify         # daha sonra bütünlüğü doğrula

Notlar:
  * URL'ler zamanla değişebilir. İndirme başarısız olursa script net bir uyarı verir;
    o zaman dosyaları elle indirip `data/skab/{valve1,valve2}/*.csv` ve
    `data/batadal/BATADAL_dataset04.csv` konumlarına koyun (bkz. README "Veri Kurulumu").
  * Bağımlılık yok: yalnızca Python standart kütüphanesi (urllib, zipfile, hashlib).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
SKAB_DIR = DATA_ROOT / "skab"
BATADAL_DIR = DATA_ROOT / "batadal"
CHECKSUMS_FILE = DATA_ROOT / "CHECKSUMS.sha256"

# --- Kaynaklar (değişebilir; başarısız olursa README'deki elle indirme talimatına bakın) ---
SKAB_ZIP_URL = "https://github.com/waico/SKAB/archive/refs/heads/master.zip"
SKAB_GROUPS = ("valve1", "valve2")  # ana benchmark grupları
# BATADAL Training Dataset 2 = BATADAL_dataset04.csv
BATADAL_URLS = (
    "https://www.batadal.net/data/BATADAL_dataset04.csv",
    # Yedek aynalar (gerekirse buraya eklenir):
    # "https://raw.githubusercontent.com/.../BATADAL_dataset04.csv",
)
BATADAL_TRAINING_FILE = "BATADAL_dataset04.csv"

_USER_AGENT = {"User-Agent": "yazlab2-downloader/1.0"}


def _fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=_USER_AGENT)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (bilinen URL)
        return resp.read()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- download
def download_skab() -> bool:
    print(f"[SKAB] zip indiriliyor: {SKAB_ZIP_URL}")
    try:
        raw = _fetch(SKAB_ZIP_URL, timeout=180)
    except Exception as exc:  # noqa: BLE001
        print(f"[SKAB] HATA: indirme başarısız ({exc}).", file=sys.stderr)
        return False

    extracted = 0
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for member in zf.namelist():
            # Arşiv içi yol: SKAB-master/data/valve1/0.csv ...
            parts = member.split("/")
            if "data" not in parts:
                continue
            di = parts.index("data")
            tail = parts[di + 1 :]  # ['valve1', '0.csv']
            if len(tail) != 2 or tail[0] not in SKAB_GROUPS or not tail[1].endswith(".csv"):
                continue
            dest = SKAB_DIR / tail[0] / tail[1]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))
            extracted += 1

    if extracted == 0:
        print("[SKAB] HATA: arşivde valve1/valve2 CSV bulunamadı (yapı değişmiş olabilir).",
              file=sys.stderr)
        return False
    print(f"[SKAB] {extracted} CSV çıkarıldı → {SKAB_DIR}")
    return True


def download_batadal() -> bool:
    BATADAL_DIR.mkdir(parents=True, exist_ok=True)
    dest = BATADAL_DIR / BATADAL_TRAINING_FILE
    for url in BATADAL_URLS:
        print(f"[BATADAL] indiriliyor: {url}")
        try:
            raw = _fetch(url, timeout=120)
        except Exception as exc:  # noqa: BLE001
            print(f"[BATADAL] uyarı: bu kaynak başarısız ({exc}).", file=sys.stderr)
            continue
        # Basit sağlık kontrolü: CSV başlığı DATETIME içermeli.
        if b"DATETIME" not in raw[:512].upper():
            print("[BATADAL] uyarı: beklenmeyen içerik (DATETIME başlığı yok), atlanıyor.",
                  file=sys.stderr)
            continue
        dest.write_bytes(raw)
        print(f"[BATADAL] kaydedildi → {dest}")
        return True

    print("[BATADAL] HATA: hiçbir kaynaktan indirilemedi. README 'Veri Kurulumu' bölümüne "
          "bakıp dosyayı elle yerleştirin.", file=sys.stderr)
    return False


def cmd_download() -> int:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    ok_skab = download_skab()
    ok_batadal = download_batadal()
    if ok_skab and ok_batadal:
        print("\n✓ Tüm veriler indirildi. Hash kaydı için: "
              "`python scripts/download_data.py manifest`")
        return 0
    print("\n✗ Bazı indirmeler başarısız. Eksikleri elle tamamlayın (README → Veri Kurulumu).",
          file=sys.stderr)
    return 1


# --------------------------------------------------------------------------- manifest/verify
def _iter_data_files():
    for base in (SKAB_DIR, BATADAL_DIR):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.csv")):
            yield p


def cmd_manifest() -> int:
    files = list(_iter_data_files())
    if not files:
        print("Manifest yazılamadı: data/ altında CSV yok. Önce `download` çalıştırın.",
              file=sys.stderr)
        return 1
    lines = [f"{sha256_of(p)}  {p.relative_to(DATA_ROOT).as_posix()}" for p in files]
    CHECKSUMS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✓ {len(lines)} dosyanın SHA256'sı yazıldı → {CHECKSUMS_FILE}")
    return 0


def cmd_verify() -> int:
    if not CHECKSUMS_FILE.exists():
        print(f"CHECKSUMS bulunamadı: {CHECKSUMS_FILE}. Önce `manifest` çalıştırın.",
              file=sys.stderr)
        return 1
    expected: dict[str, str] = {}
    for line in CHECKSUMS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(maxsplit=1)
        expected[rel.strip()] = digest

    failures = 0
    for rel, digest in expected.items():
        path = DATA_ROOT / rel
        if not path.exists():
            print(f"  EKSİK : {rel}")
            failures += 1
            continue
        actual = sha256_of(path)
        if actual != digest:
            print(f"  BOZUK : {rel}\n          beklenen {digest}\n          bulunan  {actual}")
            failures += 1
    if failures:
        print(f"\n✗ {failures} dosya doğrulamayı geçemedi.", file=sys.stderr)
        return 1
    print(f"✓ {len(expected)} dosya bütünlük doğrulamasını geçti.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="SKAB + BATADAL verisini indir")
    sub.add_parser("manifest", help="Mevcut dosyaların SHA256'sını CHECKSUMS'a yaz")
    sub.add_parser("verify", help="Mevcut dosyaları CHECKSUMS ile doğrula")
    args = parser.parse_args()

    return {
        "download": cmd_download,
        "manifest": cmd_manifest,
        "verify": cmd_verify,
    }[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
