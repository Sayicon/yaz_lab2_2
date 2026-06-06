"""dashboard/index.html'in Section 2 (timeline) verisini gerçek tahminlerle doldurur.

`results/prediction_timeline/{skab,batadal}_timeline.json` dosyalarından sensör sinyali
(görüntü için 0-1 min-max normalize), ground truth ve her modelin per-step etiketlerini
okuyup HTML'deki `timelineData` JS sabitine enjekte eder; sentetik placeholder üreteçleri
(mulberry32/buildSensor/buildPred) kaldırılır. İki marker arasına yazar → idempotent
(tekrar çalıştırılınca üzerine yazar). `scripts/export_predictions.py` yeniden koşulduğunda
bu da yeniden koşulur.

Çalıştırma: python scripts/build_dashboard_data.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMELINE_DIR = ROOT / "results" / "prediction_timeline"
HTML = ROOT / "dashboard" / "index.html"

# Frontend planındaki sensör seçimi (yoksa ilk sütuna düşülür).
SENSOR_PREF = {"skab": "Pressure", "batadal": "P_J280"}

START = "// >>> TIMELINE_DATA_START (auto-filled by scripts/build_dashboard_data.py)"
END = "// >>> TIMELINE_DATA_END"


def _minmax(values):
    vals = [float(v) for v in values]
    lo, hi = min(vals), max(vals)
    rng = hi - lo
    if rng == 0:
        return [0.5 for _ in vals]
    return [round((v - lo) / rng, 4) for v in vals]


def _build_dataset(name: str) -> dict:
    data = json.loads((TIMELINE_DIR / f"{name}_timeline.json").read_text(encoding="utf-8"))
    sensor_values = data["sensor_values"]
    col = SENSOR_PREF.get(name)
    if col not in sensor_values:
        col = next(iter(sensor_values))  # fallback: ilk sensör
    models = {m: info["labels"] for m, info in data["models"].items()}
    n = len(data["ground_truth"])
    print(f"  {name}: sensor='{col}', N={n}, models={list(models)}")
    return {
        "sensor_column": col,
        "sensor_values": _minmax(sensor_values[col]),
        "ground_truth": [int(x) for x in data["ground_truth"]],
        "models": models,
    }


def main() -> None:
    timeline = {name: _build_dataset(name) for name in ("skab", "batadal")}
    js_literal = "const timelineData = " + json.dumps(timeline, ensure_ascii=False) + ";"
    model_order = 'const MODEL_ORDER = ["lstm","cnn1d","gru","automata"];'
    block = f"{START}\n{js_literal}\n{model_order}\n{END}"

    html = HTML.read_text(encoding="utf-8")

    if START in html and END in html:
        html = re.sub(re.escape(START) + r".*?" + re.escape(END), block, html, flags=re.DOTALL)
    else:
        # İlk koşu: sentetik üreteçler + placeholder timelineData + MODEL_ORDER bloğunu değiştir.
        pattern = re.compile(
            r"function mulberry32.*?const MODEL_ORDER = \[\"lstm\",\"cnn1d\",\"gru\",\"automata\"\];",
            re.DOTALL,
        )
        if not pattern.search(html):
            raise SystemExit("HATA: enjeksiyon noktası bulunamadı (HTML beklenenden farklı).")
        html = pattern.sub(lambda _m: block, html, count=1)
        # Yanıltıcı placeholder yorumunu güncelle.
        html = html.replace(
            "--- PLACEHOLDER ARRAYS, deterministically generated below ---",
            "--- REAL ARRAYS, auto-filled from results/prediction_timeline/*.json ---",
        )

    HTML.write_text(html, encoding="utf-8")
    print(f"OK -> {HTML} güncellendi (gerçek timeline verisi enjekte edildi).")


if __name__ == "__main__":
    main()
