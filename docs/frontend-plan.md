# Frontend Plan — AnomalyLens Dashboard
# Claude Design Prompt

---

Aşağıdaki metni Claude Design'a (claude.ai/design) yapıştır.
Çıktı HTML'i aldıktan sonra `dashboard/index.html` olarak kaydet ve bana ver.

Veri dosyaları:
- `results/prediction_timeline/skab_timeline.json`   → 350 satır, 2 model
- `results/prediction_timeline/batadal_timeline.json` → 450 satır, 4 model
- `results/tables/baseline_f1.csv`                   → aggregate F1 tablosu
- `results/tables/mcnemar_batadal.csv`                → istatistik testleri
- `results/tables/param_sweep_f1.csv`                 → parametre grid arama

---

## PROMPT (bunu Claude Design'a yapıştır)

---

Build a dark-themed, single-page research dashboard called **AnomalyLens** for a university ML project comparing anomaly detection models on industrial sensor data. The page is fully static — all data must be hard-coded in JavaScript, no fetch calls, works when opened from disk.

---

### Design System

- Background: `#0a0e1a`
- Card surface: `#111827`, border `1px solid rgba(255,255,255,0.08)`
- Accent: `#6366f1` (indigo)
- Normal/safe color: `#10b981` (emerald)
- Anomaly/danger color: `#ef4444` (red)
- Text: `#e2e8f0` (primary), `#64748b` (muted)
- Fonts: Inter for UI, JetBrains Mono (Google Fonts) for data values
- Border radius: 8px. No heavy shadows, no gradients on text.
- Overall feel: a tool a researcher actually uses. Dense, precise. Not a marketing page.

---

### Navigation

Fixed top bar (52px tall, `#0d1117`, 1px bottom border).
Left: "AnomalyLens" in semibold + small subtitle "SKAB · BATADAL · Automata vs Deep Learning".
Right: three anchor links — "Overview", "Timeline", "Parameters".

---

### Section 1 — Overview (id="overview")

**Four summary stat cards** in a 4-column grid:

| Metric | Value | Sub-label |
|---|---|---|
| Best F1 (SKAB) | 0.840 | GRU · Original |
| Best F1 (BATADAL) | 0.166 | Automata · w=6 α=3 |
| Total Runs | 216 | 2 datasets × 4 models × 3 scenarios × 5 seeds |
| Tests Passed | 131 / 131 | Full test suite green |

Each card: left-side colored accent bar (4px wide, indigo), large number in JetBrains Mono, small muted sub-label.

---

**Model Comparison Bar Chart** — title "Baseline F1 Scores"

Two toggle pill groups:
- Dataset: **SKAB** | BATADAL
- Scenario: **Original** | Noise | Unseen

Draw a horizontal grouped bar chart in pure SVG (no library). Four bars per group (one group, four models). Bar colors: `lstm=#6366f1`, `cnn1d=#8b5cf6`, `gru=#a78bfa`, `automata=#10b981`. Add thin error bar lines (±std). Y-axis 0.0–1.0 with gridlines. Hover tooltip showing model, F1, std.

Hard-code this data:

```js
const baselineF1 = [
  {dataset:"skab",    model:"lstm",     scenario:"original", mean:0.8318, std:0.0028},
  {dataset:"skab",    model:"cnn1d",    scenario:"original", mean:0.8174, std:0.0094},
  {dataset:"skab",    model:"gru",      scenario:"original", mean:0.8401, std:0.0138},
  {dataset:"skab",    model:"automata", scenario:"original", mean:0.1221, std:0.0000},
  {dataset:"skab",    model:"lstm",     scenario:"noise",    mean:0.8253, std:0.0034},
  {dataset:"skab",    model:"cnn1d",    scenario:"noise",    mean:0.8139, std:0.0065},
  {dataset:"skab",    model:"gru",      scenario:"noise",    mean:0.8376, std:0.0134},
  {dataset:"skab",    model:"automata", scenario:"noise",    mean:0.1180, std:0.0072},
  {dataset:"skab",    model:"lstm",     scenario:"unseen",   mean:0.8318, std:0.0028},
  {dataset:"skab",    model:"cnn1d",    scenario:"unseen",   mean:0.8174, std:0.0094},
  {dataset:"skab",    model:"gru",      scenario:"unseen",   mean:0.8401, std:0.0138},
  {dataset:"skab",    model:"automata", scenario:"unseen",   mean:0.1221, std:0.0000},
  {dataset:"batadal", model:"lstm",     scenario:"original", mean:0.0000, std:0.0000},
  {dataset:"batadal", model:"cnn1d",    scenario:"original", mean:0.0000, std:0.0000},
  {dataset:"batadal", model:"gru",      scenario:"original", mean:0.0118, std:0.0263},
  {dataset:"batadal", model:"automata", scenario:"original", mean:0.1356, std:0.0000},
  {dataset:"batadal", model:"lstm",     scenario:"noise",    mean:0.0033, std:0.0073},
  {dataset:"batadal", model:"cnn1d",    scenario:"noise",    mean:0.0000, std:0.0000},
  {dataset:"batadal", model:"gru",      scenario:"noise",    mean:0.0117, std:0.0261},
  {dataset:"batadal", model:"automata", scenario:"noise",    mean:0.1394, std:0.0062},
  {dataset:"batadal", model:"lstm",     scenario:"unseen",   mean:0.0000, std:0.0000},
  {dataset:"batadal", model:"cnn1d",    scenario:"unseen",   mean:0.0000, std:0.0000},
  {dataset:"batadal", model:"gru",      scenario:"unseen",   mean:0.0118, std:0.0263},
  {dataset:"batadal", model:"automata", scenario:"unseen",   mean:0.1356, std:0.0000},
];
```

---

### Section 2 — Prediction Timeline (id="timeline") ← MAIN FEATURE

Title: "Model Predictions vs. Ground Truth"
Subtitle: "Each row shows what one model decided at every moment. Red = anomaly detected, green = normal."

**Dataset selector** at the top: **SKAB** | **BATADAL** (pill toggle, switches all charts below).

The section renders the following stacked chart layout for the selected dataset:

#### 2a — Sensor Signal Chart (top)

An SVG line chart, full container width, 160px tall.

- X axis: time step index (0 to N)
- Y axis: normalized sensor value (0–1 range, min-max scaled for display only)
- For SKAB: show "Pressure" sensor as a white/light-gray line
- For BATADAL: show "P_J280" (pressure at junction 280) as a white/light-gray line
- Behind the line: shade the ground-truth anomaly regions with a semi-transparent red (`rgba(239,68,68,0.15)`) band spanning the full chart height
- The red shading represents real labeled anomalies in the data

Add a small legend: a red filled rectangle labeled "Ground Truth Anomaly", a light line labeled "Sensor Signal".

#### 2b — Model Prediction Rows (below the sensor chart)

For each model that has data for the selected dataset, render a separate horizontal row. Each row:

- **Row label** (left, 80px wide): model name in JetBrains Mono, vertically centered
- **Prediction strip** (right, rest of width): a sequence of thin vertical bars, one per time step
  - `#10b981` (green) if prediction = 0 (normal)
  - `#ef4444` (red) if prediction = 1 (anomaly detected)
  - `#374151` (gray) if prediction = -1 (no data)
- All strips are the same width, aligned with the sensor chart above

The rows appear in this order: LSTM, CNN1D, GRU, Automata (skip if no data).

Below all rows, add a thin strip showing the **ground truth** using the same color scheme (red/green per timestep). Label it "Ground Truth" on the left.

#### 2c — Insight Panel

Below the chart rows, a highlighted callout box (different background, subtle border) with:

**For SKAB:**
> "On SKAB, deep learning models (LSTM F1=0.83, GRU F1=0.84) correctly identify most anomaly windows. The automaton (F1=0.12) misses most — its normal-behavior model struggles with high sensor variance in this dataset."

**For BATADAL:**
> "On BATADAL, deep learning models predict nearly zero anomalies (LSTM F1≈0, CNN1D F1≈0). The automaton detects 93 windows as anomalous vs. 57 ground truth — it over-flags but still outperforms DL. Reason: BATADAL's test attacks are a different type from training attacks. DL memorized attack signatures; the automaton models normal behavior and flags deviations."

Switch the callout text when the dataset toggle changes.

**Hard-code this data** for the timeline (already exported from the real models):

```js
const timelineData = {
  skab: {
    sensor_column: "Pressure",
    // 350 values — paste from results/prediction_timeline/skab_timeline.json
    sensor_values: [ /* skab_timeline.json -> sensor_values["Pressure"] */ ],
    ground_truth:  [ /* skab_timeline.json -> ground_truth */ ],
    models: {
      lstm:     [ /* skab_timeline.json -> models.lstm.labels */ ],
      automata: [ /* skab_timeline.json -> models.automata.labels */ ],
    }
  },
  batadal: {
    sensor_column: "P_J280",
    // 450 values — paste from results/prediction_timeline/batadal_timeline.json
    sensor_values: [ /* batadal_timeline.json -> sensor_values["P_J280"] */ ],
    ground_truth:  [ /* batadal_timeline.json -> ground_truth */ ],
    models: {
      lstm:     [ /* batadal_timeline.json -> models.lstm.labels */ ],
      cnn1d:    [ /* batadal_timeline.json -> models.cnn1d.labels */ ],
      gru:      [ /* batadal_timeline.json -> models.gru.labels */ ],
      automata: [ /* batadal_timeline.json -> models.automata.labels */ ],
    }
  }
};
```

> Note: I will fill in the actual array values from the JSON files before deploying.
> The JSON files are at: results/prediction_timeline/skab_timeline.json and batadal_timeline.json

---

### Section 3 — Parameters (id="parameters")

#### 3a — Parameter Sensitivity Heatmap

Title: "Automata Parameter Sensitivity (F1)"
Subtitle: "Grid search over SAX window size x alphabet size."

Two 4×4 heatmaps side by side (SKAB left, BATADAL right). Each cell = 64×64px colored square with the F1 value in JetBrains Mono 11px centered. Color scale from `#1e3a5f` (F1=0, dark blue) through `#6366f1` (mid) to `#10b981` (F1=max, green). Highlight best cell with amber `#f59e0b` 2px border.

Row labels: window = 3,4,5,6. Column labels: alphabet = 3,4,5,6.

Data:

```js
const sweepData = [
  {ds:"skab",    w:3,a:3,f1:0.1115},{ds:"skab",    w:3,a:4,f1:0.1263},
  {ds:"skab",    w:3,a:5,f1:0.1205},{ds:"skab",    w:3,a:6,f1:0.0989},
  {ds:"skab",    w:4,a:3,f1:0.1479},{ds:"skab",    w:4,a:4,f1:0.0977},
  {ds:"skab",    w:4,a:5,f1:0.1148},{ds:"skab",    w:4,a:6,f1:0.1607},
  {ds:"skab",    w:5,a:3,f1:0.1190},{ds:"skab",    w:5,a:4,f1:0.1313},
  {ds:"skab",    w:5,a:5,f1:0.1762},{ds:"skab",    w:5,a:6,f1:0.2401},
  {ds:"skab",    w:6,a:3,f1:0.1090},{ds:"skab",    w:6,a:4,f1:0.1704},
  {ds:"skab",    w:6,a:5,f1:0.2470},{ds:"skab",    w:6,a:6,f1:0.2944},
  {ds:"batadal", w:3,a:3,f1:0.0899},{ds:"batadal", w:3,a:4,f1:0.1302},
  {ds:"batadal", w:3,a:5,f1:0.1279},{ds:"batadal", w:3,a:6,f1:0.0843},
  {ds:"batadal", w:4,a:3,f1:0.1356},{ds:"batadal", w:4,a:4,f1:0.1592},
  {ds:"batadal", w:4,a:5,f1:0.1661},{ds:"batadal", w:4,a:6,f1:0.1373},
  {ds:"batadal", w:5,a:3,f1:0.1418},{ds:"batadal", w:5,a:4,f1:0.1616},
  {ds:"batadal", w:5,a:5,f1:0.1514},{ds:"batadal", w:5,a:6,f1:0.1349},
  {ds:"batadal", w:6,a:3,f1:0.1662},{ds:"batadal", w:6,a:4,f1:0.1574},
  {ds:"batadal", w:6,a:5,f1:0.1588},{ds:"batadal", w:6,a:6,f1:0.1498},
];
```

#### 3b — McNemar Statistical Significance Table

Title: "McNemar Test — BATADAL Pairwise Significance"
Subtitle: "Are two models' error distributions statistically different? p < 0.001 = highly significant."

Table columns: Model A | Model B | p-value | Verdict

Color the p-value cell: p < 0.001 → red bold "< 0.001 ***", p < 0.05 → amber "significant *", else gray "n.s."

Data:

```js
const mcnemar = [
  {a:"automata",b:"lstm",  p:4.43e-14},
  {a:"automata",b:"cnn1d", p:6.39e-19},
  {a:"automata",b:"gru",   p:3.30e-13},
  {a:"lstm",    b:"cnn1d", p:0.00661 },
  {a:"lstm",    b:"gru",   p:0.8238  },
  {a:"cnn1d",   b:"gru",   p:0.00372 },
];
```

---

### Footer

Centered single line in muted text: "YazLab II · Kocaeli Universitesi BSM · 2025-2026"

---

### Technical Rules

- Single HTML file. Zero npm, zero bundler.
- Only two external resources allowed: Google Fonts (Inter + JetBrains Mono) loaded in `<head>`.
- All charts: pure SVG drawn with JavaScript. No canvas, no Chart.js, no D3.
- All data: hard-coded JS constants at the top of the script tag.
- No fetch() anywhere — must work as file:// URL.
- Dataset toggle: fast CSS opacity transition, no page reload.
- Buttons/toggles: real `<button>` elements with aria-pressed.
- Output: one self-contained `index.html` file.

---

## Veri Doldurma Adımı (Claude Design'dan HTML aldıktan sonra bana ver)

HTML'de `/* ... */` ile işaretlenmiş placeholder'ları dolduracağım:

```
results/prediction_timeline/skab_timeline.json  -> sensor_values["Pressure"] + ground_truth + models
results/prediction_timeline/batadal_timeline.json -> sensor_values["P_J280"] + ground_truth + models
```

Script çalıştır, JSON'ları oluştur, bana ver — ben import ederim.
