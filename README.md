<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=220&section=header&text=Anomali%20Tespiti&fontSize=52&fontColor=ffffff&animation=fadeIn&fontAlignY=40&desc=Derin%20%C3%96%C4%9Frenme%20%C2%B7%20A%C3%A7%C4%B1klanabilir%20Otomata%20%C2%B7%20SKAB%20%26%20BATADAL&descAlignY=62&descSize=16&descColor=a0c4ff" width="100%" alt="banner" />

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn"></a>
  <img src="https://img.shields.io/badge/Hydra-config-1f6f93" alt="Hydra">
  <img src="https://img.shields.io/badge/tests-131%20passed-2ea44f?logo=pytest" alt="tests">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

<img src="https://skillicons.dev/icons?i=python,pytorch,git,github" height="32" alt="teknoloji yığını" />

<p><em>Kocaeli Üniversitesi · Bilgisayar Mühendisliği · YazLab II — Proje 2</em></p>

</div>

---

## 📋 İçindekiler

| | |
|---|---|
| [🎯 Proje Özeti](#-proje-özeti) | [📊 Sonuçlar](#-sonuçlar) |
| [🗺️ Pipeline](#️-pipeline) | [🧭 Tartışma](#-tartışma) |
| [📦 Veri Setleri](#-veri-setleri) | [📐 Tasarım Kararları](#-tasarım-kararları) |
| [🧹 Ön İşleme](#-veri-ön-i̇şleme) | [🚧 Sınırlılıklar](#-sınırlılıklar) |
| [🤖 Modeller](#-modeller) | [🚀 Kurulum](#-kurulum) |
| [💡 Açıklanabilirlik](#-açıklanabilirlik-modülü) | [👥 Yazarlar](#-yazarlar) |
| [🧪 Deneysel Tasarım](#-deneysel-tasarım) | |

---

## 🎯 Proje Özeti

Bu proje, aynı zaman serisi anomali tespiti problemini **iki zıt paradigmayla** çözüp sonuçları sistematik olarak karşılaştırır:

| | 🧠 Derin Öğrenme | 🔬 Olasılıksal Otomata |
|---|---|---|
| Modeller | LSTM · 1D-CNN · GRU | PAA + SAX + geçiş matrisi |
| Girdi | Tüm sensörler (çok değişkenli) | PC1 (tek boyutlu sembolik akış) |
| Karar mekanizması | softmax sınıflandırma | path probability < eşik |
| **Açıklanabilirlik** | ❌ kara kutu | ✅ her adım için JSON gerekçe |

Çıktı yalnızca bir performans tablosu değil; otomatanın her kararının olasılıksal gerekçesini (hangi state'te, hangi geçiş, ne kadar olası) **JSON** olarak üreten bir açıklanabilirlik modülüdür.

---

## 🗺️ Pipeline

```mermaid
flowchart LR
    A[Zaman Serisi\nSKAB · BATADAL] --> B[Ön İşleme\nnormalize · PCA\nyalnız train-fit]
    B --> C[🧠 Derin Öğrenme\nLSTM · 1D-CNN · GRU\ntüm sensörler]
    B --> D[🔣 Sembolizasyon\nPC1 → PAA → SAX\npattern stream]
    D --> E[🔬 Otomata\ngeçiş matrisi + Laplace\npath probability eşiği]
    C --> F[📊 Değerlendirme\nF1 · PR/ROC\nWilcoxon · McNemar]
    E --> F
    E --> G[💡 Açıklanabilirlik\nkarar trace · güven\nstate diagram]
```

---

## 📦 Veri Setleri

| | **SKAB** | **BATADAL** |
|---|---|---|
| Kaynak | [github.com/waico/SKAB](https://github.com/waico/SKAB) | [batadal.net](https://www.batadal.net) — Training Dataset 2 |
| Boyut | 22.472 satır · 20 dosya · 8 sensör | 4.177 satır · 43 sensör |
| Anomali oranı | **~%34.8** (dengeli) | **~%5.2** (dengesiz, zero-day) |
| Etiket | `anomaly` sütunu | `ATT_FLAG` (`1`=saldırı, `-999`=normal) |
| Doğa | durağan, çok-dosyalı | non-stationary, su altyapısı siber saldırısı |
| Bölme | `StratifiedGroupKFold` | zaman sıralı %60/20/20 |

İki veri seti **bilinçli zıt**: SKAB dengeli/durağan, BATADAL dengesiz/non-stationary. Bu zıtlık, iki paradigmanın güçlü-zayıf yönlerini ortaya çıkarır.

Veri repoya **dahil değil** (`.gitignore → data/`), tek komutla indirilir (SHA256 doğrulamalı):

```bash
python scripts/download_data.py download
```

> **EDA bulgusu:** BATADAL'da PC1 varyansın yalnızca **%20.3**'ünü açıklıyor. Otomata tek boyutla çalıştığından bu bir bilgi kaybı riskidir (bkz. `docs/DECISIONS.md` #9).

<div align="center">
<img src="results/figures/eda_batadal_attflag_timeline.png" width="80%" alt="BATADAL saldırı zaman çizelgesi">
<br/><sub>BATADAL saldırıları 5 ayrı blok halinde — train (ilk %60) ve test (son %20) <b>farklı</b> saldırı türleri içerir.</sub>
</div>

---

## 🧹 Veri Ön İşleme

Tüm dönüşümler **yalnızca eğitim verisinde `fit`**, geçerlilik/test setine sadece `transform` uygulanır. Bu kural mimari olarak zorunlu kılınmış ve `test_data_leakage.py` ile otomatik test edilmiştir.

- **Normalize:** `StandardScaler` — train mean/std ile tüm setlere uygulanır.
- **PCA:** Otomata için `n_components=1` (PC1); DL için **PCA yok** — tüm sensörler girdi olarak kullanılır.
- **SAX breakpoint'leri:** Train dağılımından öğrenilir; test verisi eşikleri değiştiremez.
- **Sliding window:** `source_file` sınırını **aşmaz** — SKAB'da farklı CSV'ler pencerede birleşmez.
- **Gürültü:** Gaussian gürültü normalize **sonrası**, her sensörün train std'si oranında uygulanır.

---

## 🤖 Modeller

### Derin Öğrenme (`src/models/`)

Ortak `BaseModel` arayüzü ve `TorchSequenceClassifier` tabanı. Üç model:

- **LSTM:** 2 katman, hidden=64, dropout=0.2
- **1D-CNN:** Conv1D + BatchNorm + MaxPool, channels=[32,64]
- **GRU:** 2 katman, hidden=64 (opsiyonel üçüncü model)

Ortak eğitim döngüsü: AdamW · `class_weight=balanced` (dengesiz veri için) · NaN/Inf koruması · early stopping (patience=5) · en-iyi-val checkpoint. Girdi şekli: `(batch, seq_len, features)`.

### Olasılıksal Otomata (`src/automata/`)

1. **PAA** → PC1 sinyalini `window_size` segment ortalamasına indirir
2. **SAX** → her segmenti alfabeye (`a,b,c...`) çevirir (Gauss quantile eşikleri, train-fit)
3. **Pattern stream** → `window_size` uzunlukta kayan kelimeler (state'ler), `source_file` sınırına saygılı
4. **Geçiş matrisi** → seyrek sözlük `{from: {to: count}}` + **Laplace smoothing** (α=1, sıfır olasılık yok) + **log-space** path probability (underflow yok)
5. **Anomaly eşiği** → train dağılımının **5. percentile**'ı (veri-bağımlı, parametre-bağımsız)
6. **Unseen handling** → sözlükte olmayan pattern, en yakın bilinene Levenshtein ile eşlenir (deterministik tie-break)

---

## 💡 Açıklanabilirlik Modülü (`src/explainability/`)

Otomatanın her kararı PDF formatında bir **karar izine** döküldür:

```json
{
  "time_step": 1,
  "state": "acca",
  "pattern": "acca",
  "status": "seen",
  "mapped_to": null,
  "probability": 0.0235,
  "log_probability": -3.7495,
  "decision": 0
}
```

Her adımda: hangi state, pattern tanınıyor mu (`seen`/`unseen`), geçiş olasılığı, karar (0/1). `ConfidenceScorer` her karara ayrıca **Low/Medium/High** güven etiketi verir. Örnek karar çıktıları: `results/decisions_samples/`.

<div align="center">
<img src="results/figures/state_diagram_best.png" width="65%" alt="Otomata state diyagramı">
<br/><sub>En iyi konfigürasyonun state geçiş diyagramı (w=6, a=6, SKAB). Kenar kalınlığı geçiş olasılığı.</sub>
</div>

---

## 🧪 Deneysel Tasarım

**Aşama 1 — Baseline (120 deney):** `2 veri × 4 model × 3 senaryo × 5 seed`
- Sabit parametreler: window=4, alphabet=3
- Senaryolar: `original` · `noise` (σ=0.10×train_std) · `unseen`
- Seed'ler: `[42, 123, 2026, 7, 999]`

**Aşama 2 — Parametre Duyarlılığı (96 deney):** `window ∈ {3,4,5,6} × alphabet ∈ {3,4,5,6} × 2 veri × 3 seed`

Tüm deneyler Colab T4 GPU'da `notebooks/run_experiments.ipynb` ile koşuldu.

---

## 📊 Sonuçlar

### Baseline F1 (mean ± std)

| Model | SKAB · original | SKAB · noise | BATADAL · original | BATADAL · noise |
|---|:---:|:---:|:---:|:---:|
| 🔬 **Automata** | 0.122 | 0.118 ± .007 | **0.136** | **0.139 ± .006** |
| 🧠 LSTM | **0.832 ± .003** | 0.825 ± .003 | 0.000 | 0.003 ± .007 |
| 🧠 1D-CNN | 0.817 ± .009 | 0.814 ± .007 | 0.000 | 0.000 |
| 🧠 GRU | 0.840 ± .014 | 0.838 ± .013 | 0.012 ± .026 | 0.012 ± .026 |

> **Accuracy yanıltıcıdır.** BATADAL'da DL modellerinin accuracy'si %85–89 fakat F1≈0 — "hep normal" diyerek hiçbir saldırıyı yakalamıyorlar. Dengesiz veride doğru ölçüt **F1 ve PR eğrisidir**.

### İstatistiksel Anlamlılık — McNemar (BATADAL test seti)

| Karşılaştırma | Otomata✓/DL✗ (b) | DL✓/Otomata✗ (c) | p-değeri |
|---|:---:|:---:|:---:|
| Automata vs LSTM | 132 | 36 | **4.4 × 10⁻¹⁴** |
| Automata vs 1D-CNN | 137 | 27 | **6.4 × 10⁻¹⁹** |
| Automata vs GRU | 133 | 39 | **3.3 × 10⁻¹³** |

### Görsel Sonuçlar

<div align="center">
<img src="results/figures/confusion_skab_lstm_original.png" width="32%" alt="SKAB LSTM">
<img src="results/figures/confusion_skab_automata_original.png" width="32%" alt="SKAB Automata">
<img src="results/figures/confusion_batadal_automata_original.png" width="32%" alt="BATADAL Automata">
<br/><sub>Soldan: SKAB-LSTM (güçlü) · SKAB-Automata (düşük recall) · BATADAL-Automata (en iyi DL baseline)</sub>
</div>

<div align="center">
<img src="results/figures/pr_skab_automata_original.png" width="40%" alt="PR SKAB">
<img src="results/figures/pr_batadal_automata_original.png" width="40%" alt="PR BATADAL">
<br/><sub>Precision-Recall eğrileri: SKAB (sol) ve BATADAL (sağ).</sub>
</div>

### Parametre Duyarlılığı

<div align="center">
<img src="results/figures/sweep_f1_skab.png" width="46%" alt="SKAB F1 heatmap">
<img src="results/figures/sweep_f1_batadal.png" width="46%" alt="BATADAL F1 heatmap">
<br/><sub>window × alphabet → F1. SKAB: en iyi w6/a6=<b>0.294</b>. BATADAL: en iyi w6/a3=<b>0.166</b>.</sub>
</div>

<div align="center">
<img src="results/figures/sweep_state_count_skab.png" width="46%" alt="state sayısı">
<img src="results/figures/sweep_transition_density_skab.png" width="46%" alt="geçiş yoğunluğu">
<br/><sub>window/alphabet büyüdükçe state sayısı artar, geçiş yoğunluğu düşer → açıklanabilirlik ile çözünürlük arasında takas.</sub>
</div>

---

## 🧭 Tartışma

### Neden BATADAL'da DL F1≈0?

`scripts/investigate_batadal.py` ile model-agnostik araştırma (RandomForest):

| Test | F1 | Yorum |
|---|:---:|---|
| RF train→test | **0.000** | DL'e özgü değil → kod hatası değil |
| RF test-içi 5-fold CV | **0.825** | Sinyal var, veri rastgele değil |
| Train/test imza cosine | **≈ 0** | Farklı saldırı tipleri (zero-day) |

BATADAL kasıtlı bir **zero-day benchmark**'ıdır. Supervised DL öğrendiği imzaları ezberler; görülmemiş türe genelleyemez. Otomata ise *normal davranışı* modeller ve her sapmayı işaretler.

### Paradigma Özeti

| | 🧠 Derin Öğrenme | 🔬 Otomata |
|---|---|---|
| Durağan/dengeli (SKAB) | ✅ güçlü (F1 ~0.83) | zayıf (~0.12) |
| Zero-day/dengesiz (BATADAL) | ❌ çöküyor (~0) | ✅ dayanıklı (~0.14) |
| Gürültü dayanıklılığı | ✅ | ✅ |
| Açıklanabilirlik | ❌ | ✅ |
| Hesaplama | GPU gerekir | CPU yeterli |

---

## 📐 Tasarım Kararları

Tam gerekçeler: [`docs/DECISIONS.md`](docs/DECISIONS.md)

| # | Karar | Seçim |
|---|---|---|
| 1 | Veri seti | SKAB + BATADAL (ana PDF Bölüm III) |
| 2 | BATADAL etiket | `ATT_FLAG` (resmi; fail-fast doğrulama) |
| 3 | Otomata granülaritesi | window→sample broadcast (McNemar uyumu) |
| 4 | Anomaly eşiği | train 5. percentile (parametre-bağımsız) |
| 5 | Unseen | doğal unseen rate (PDF Bölüm VI.A) |
| 6 | BATADAL supervised | train'de saldırı var → supervised |
| 7 | GRU | bonus 3. model |
| 8 | Noise σ | 0.10 default + {0.05, 0.20} duyarlılık |
| 9 | PCA | otomata=PC1, DL=tüm sensörler |
| + | Class weighting | `balanced` (dengesizliği ele aldık; yine de BATADAL'ı kurtarmadı) |

---

## 🚧 Sınırlılıklar

- **PC1 bilgi kaybı:** BATADAL'da %20.3 varyans — çok bileşenli otomata denenebilir.
- **Adil DL rakibi:** BATADAL semi-supervised; autoencoder reconstruction-error daha adil olurdu.
- **Wilcoxon gücü:** n=5 seed ile p<0.05 matematiksel olarak imkânsız (min=0.0625).

---

## 🚀 Kurulum

```bash
# Ortam
conda env create -f environment.yml && conda activate yazlab2

# Veri
python scripts/download_data.py download

# Testler
pytest -q   # 131 passed

# Tek deney
python -m src.experiments.run_single model=automata data=skab seed=42

# Parametre sweep
python scripts/run_param_sweep.py

# BATADAL araştırması
python scripts/investigate_batadal.py
```

### Proje Yapısı

```
src/
├── data/            loader · split · preprocessing · noise
├── models/          BaseModel · LSTM · 1D-CNN · GRU · trainer
├── automata/        PAA · SAX · pattern · transition · classifier
├── explainability/  decision_trace · confidence · visualizer
├── evaluation/      metrics · statistical_tests · plots · reporters
└── experiments/     run_single · run_matrix · baseline · param_sweep
config/   Hydra (tüm parametreler — hard-coded yasak)
tests/    131 test (TDD: önce test, sonra kod)
results/  tablolar · figürler (commit'lenir)
```

---

## 👥 Yazarlar

<div align="center">

| <img src="https://github.com/Sayicon.png" width="80" height="80" style="border-radius:50%"> | <img src="https://github.com/efesu.png" width="80" height="80" style="border-radius:50%"> |
|:---:|:---:|
| **Kerem Çekici** | **Efesu** |
| [![GitHub](https://img.shields.io/badge/GitHub-Sayicon-181717?logo=github)](https://github.com/Sayicon) | [![GitHub](https://img.shields.io/badge/GitHub-efesu-181717?logo=github)](https://github.com/efesu) |
| FAZ 0 · 2 · 4 · 6 · 8 | FAZ 1 · 3 · 5 · 7 |

</div>

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,50:203a43,100:0f2027&height=120&section=footer" width="100%" alt="footer" />

<sub>Kocaeli Üniversitesi · BSM YazLab II · Proje 2 · TDD · 131 test ✅</sub>

</div>
