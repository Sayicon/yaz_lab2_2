# Frontend Planlama — Anomali Tespiti Dashboard

> **Durum:** Fikir/planlama aşaması. AGENTS.md'ye faz olarak eklenmeden önce gözden geçirilecek.
> Bu dosya: (1) tasarım AI'ına atılacak prompt, (2) projeden bağlanacak öğeler, (3) savunmada ne gösterecek analizi.

---

## Amaç

Proje, akademik savunmada ve teknik gösterimde iki güçlü argüman taşıyor:
1. **Sonuç farkı:** SKAB'da DL üstün, BATADAL'da otomata üstün — tabloya bakınca anlamlı.
2. **Açıklanabilirlik:** Otomata her kararı gerekçesiyle üretiyor — bu DL'den radikal ayrım.

Statik figürler bu argümanları gösteriyor ama **yaşayan bir demo** bambaşka izlenim bırakır. Hoca veya jüri ekranda canlı bir zaman serisi üzerinde otomatanın "step-by-step neden anomali dedi"ni görürse, açıklanabilirlik soyut bir kavram olmaktan çıkıp elle tutulur hale gelir.

**Frontend'in tek cevap vermesi gereken soru:**
> "Bu model, bu noktayı neden anomali saydı?"

---

## 1) Tasarım AI Prompt'u

Aşağıdaki prompt'u Google Stitch veya Claude Artifacts'e olduğu gibi atabilirsin.

---

```
Design a dark-themed, single-page web dashboard for an academic anomaly detection project.
The project compares two paradigms: deep learning (LSTM, 1D-CNN, GRU) and a probabilistic automaton.
This dashboard will be used during a university project defense presentation.

Visual style:
- Dark background (#0d1b2a or similar deep navy)
- Accent colors: electric blue (#4cc9f0) for the automaton, orange (#f72585) for deep learning
- Clean, minimal, no gradients on cards — flat dark panels (#1a2840)
- Monospace font for numbers and JSON data, sans-serif for labels
- No animations that distract — subtle on-load fade only
- Inspired by: Grafana dark theme, Bloomberg terminal, scientific poster layout

Layout — three main sections on a single scrollable page:

SECTION 1 — "Paradigma Karşılaştırması" (top hero section, full width)
  - Two columns side by side: Deep Learning | Automaton
  - Each column shows: model name, F1 score (large number), a small confusion matrix heatmap
  - Dataset selector: toggle between SKAB and BATADAL
  - When BATADAL is selected, DL scores drop to ~0 and automaton stays ~0.14
    → this contrast is the KEY visual moment of the whole dashboard
  - Scenario selector: original / noise / unseen (three tabs)
  - Statistical significance badge: show McNemar p-value between selected model pair

SECTION 2 — "Otomata Karar İzi" (middle section, the explainability demo)
  This is the most important section. Show how the automaton makes decisions step by step.
  
  Left panel — Time series chart:
  - Line chart of a 100-sample signal (PC1 of sensor data)
  - Points colored: green = normal (decision=0), red = anomaly (decision=1)
  - Hovering a point highlights its record in the right panel
  
  Right panel — Decision trace card (updates on hover/click):
  - Show one JSON record at a time, styled like a terminal card:
    {
      "time_step": 42,
      "state": "acca",
      "pattern": "acca",
      "status": "seen",        ← green badge if seen, yellow if unseen
      "mapped_to": null,
      "probability": 0.0235,   ← small red bar if below threshold
      "log_probability": -3.75,
      "decision": 1            ← red badge if anomaly
    }
  - Below the card: one-line human explanation:
    "Bu geçiş, eğitim dağılımının en düşük %5'inden daha nadir (eşik altı) → anomali"
    or: "Pattern 'acca' daha önce görüldü. Geçiş olasılığı normal aralıkta → normal"
  
  Bottom strip — mini timeline:
  - 100 small squares in a row, colored red/green by decision
  - Click any square to jump to that time step

SECTION 3 — "Parametre Duyarlılığı" (bottom section)
  - 2×2 grid of heatmaps: window × alphabet → F1, for SKAB and BATADAL separately
  - Hovering a cell shows: "window=5, alphabet=4 → F1=0.176"
  - Best cell highlighted with a border
  - Small text below: "Büyük pencere+alfabe SKAB'da iyileştirir; BATADAL'da etkisi sınırlı"

Footer: project name, university, team member names, GitHub link

Do NOT include: login forms, CRUD operations, loading spinners, chart.js library (use D3 or plain SVG), 
unnecessary navigation. This is a read-only presentation tool.

Deliver: complete single HTML file with embedded CSS and JavaScript. All data hardcoded as JSON arrays.
```

---

## 2) Projeden Bağlanacak Öğeler

Frontend tamamen statik olabilir (veriler hardcode) veya Python backend'e bağlanabilir.
Aşağıdaki tablo ikisini de karşılayacak şekilde tasarlandı.

### 2.1 Mevcut Hazır Veriler (statik — dosyadan doğrudan alınır)

| Kaynak dosya | Frontend'de ne olur | Veri formatı |
|---|---|---|
| `results/tables/baseline_f1.csv` | Bölüm 1 F1 skorları + senaryo toggle | 24 satır → dataset/model/scenario/f1_mean |
| `results/tables/baseline_full_metrics.csv` | Precision/recall detayları (hover tooltip) | aynı yapı + accuracy |
| `results/tables/mcnemar_batadal.csv` | İstatistiksel anlamlılık badge'i | model_a, model_b, p_value |
| `results/tables/param_sweep_f1.csv` | Bölüm 3 heatmap verisi | dataset/window/alphabet/f1_mean |
| `results/decisions_samples/sample_0*.json` | Bölüm 2 karar izi demo verisi | 5 kayıt (seen/unseen/normal/anomali karışımı) |
| `results/figures/confusion_*.png` | Bölüm 1 confusion matrix görselleri | PNG, 24 adet |
| `results/figures/sweep_f1_*.png` | Bölüm 3 heatmap görselleri | PNG veya rebuild D3 ile |
| `results/figures/state_diagram_best.png` | Bölüm 2'de opsiyonel state viz panel | PNG |

### 2.2 Canlı Karar İzi için Ek Veri (statik — genişletilmiş örnek üretilmeli)

Mevcut `decisions_samples/` yalnızca 5 kayıt içeriyor. Demo için 80–120 adımlık tam bir
karar izi gerekiyor. Bu `scripts/generate_demo_trace.py` ile üretilir:

```python
# Taslak — tam script FAZ 9'da yazılacak
clf = AutomatonClassifier(...).fit(signal_train, src_train)
records = trace(signal_test[:100], src_test[:100], clf)
# → results/demo/demo_trace.json  (100 kayıt)
# → results/demo/demo_signal.json (100 float, PC1 değerleri)
```

### 2.3 Opsiyonel — Gerçek Zamanlı Backend (Python + FastAPI)

Eğer interaktif parametre değişimi istenirse (kullanıcı window/alphabet ayarlar, model yeniden koşar):

```
POST /api/predict
  body: { signal: float[], window: int, alphabet: int }
  response: { records: DecisionTrace[], f1: float, threshold: float }
```

Otomata CPU'da millisaniyeler içinde koştuğundan backend gerçek zamanlı olabilir.
DL modelleri için bu gerçekçi değil (50 epoch eğitim) — onlar için statik sonuçlar yeterli.

---

## 3) Savunmada Ne Gösterecek — Akıl Yürütme

### Savunmanın kritik anları ve frontend'in katkısı:

**Moment 1 — "Neden iki paradigma karşılaştırdınız?"**
→ Bölüm 1'i aç, SKAB'ı seç: DL 0.83, otomata 0.12. "DL açıkça üstün."
→ BATADAL'a geç: DL 0.00, otomata 0.14. "Ama bu veri setinde otomata kazanıyor."
→ Tablonun bizzat değişmesi söylemden çok daha güçlü bir argüman.

**Moment 2 — "Açıklanabilirlik nedir, pratikte ne demek?"**
→ Bölüm 2'yi aç. Zaman serisi üzerinde kırmızı noktaya tıkla.
→ Sağ panelde: `state: "acca"`, `probability: 0.023`, `decision: 1`
→ Altında: "Bu geçiş, eğitim dağılımının en düşük %5'inden daha nadir → anomali"
→ "DL bunu söyleyemez. Otomata her adımını gerekçelendirebilir."

**Moment 3 — "Parametreler sonucu nasıl etkiliyor?"**
→ Bölüm 3'ü aç. "window=6, alphabet=6 SKAB'da F1'i 0.12'den 0.29'a çıkarıyor."
→ "BATADAL'da bu etkiyi göremiyoruz — çünkü sorun parametreler değil, veri doğası."

**Moment 4 — "İstatistiksel anlamlı mı?"**
→ Bölüm 1'de McNemar badge: "automata vs LSTM, p=4.4×10⁻¹⁴"
→ "Evet, yüzlerce örnekte test ettik. Şans eseri değil."

### Ne göstermemeli:

- Kod satırları (terminale dönüşür)
- Ham CSV tabloları (rakam denizi)
- Uzun loading süreleri (canlı modeli yeniden eğitme)
- Karmaşık navigasyon (sunum sırasında kaybolunur)

---

## 4) Teknik Tercih Önerileri

| Karar | Öneri | Gerekçe |
|---|---|---|
| Format | Tek HTML dosyası | Bağımlılık yok, her bilgisayarda açılır, repoya commit edilir |
| Grafik | D3.js (CDN) veya vanilla SVG | Chart.js'ten daha esnek heatmap/trace için |
| Veri | Hardcoded JSON arrays | Backend gerektirmez, sunum offline çalışır |
| Dil | HTML/CSS/JS, Türkçe etiketler | Jüri Türkçe bekler |
| Deployment | `results/frontend/index.html` | Repoda yaşar, GitHub Pages ile opsiyonel yayın |

---

## 5) Hazırlanması Gereken Ekstra Çıktılar (backend bağımsız)

Frontend'e atılmadan önce şunların üretilmesi gerekiyor:

- [ ] `results/demo/demo_trace.json` — 80–100 adımlık tam karar izi (BATADAL test'ten bir segment)
- [ ] `results/demo/demo_signal.json` — aynı segment için PC1 float dizisi
- [ ] `results/demo/demo_metadata.json` — threshold, alphabet, window, anomaly_ratio

Bu çıktılar `scripts/generate_demo_trace.py` ile bir kerede üretilir.
