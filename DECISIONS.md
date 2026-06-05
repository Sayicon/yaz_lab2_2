# Tasarım Kararları ve Gerekçeleri

> Bu dosya, PDF'de açıkça çözülmeyen noktalardaki **akademik yorumlarımızı** ve risk
> analizi sonrası alınan **zorunlu tasarım kararlarını** gerekçeleriyle saklar.
> Sunum savunmasında bu maddeler kullanılacak; README'nin "Tasarım Kararları" bölümü
> buradan özetlenir. Yeni bir karar gerekirse **önce** ilgili `docs/*.md` güncellenir,
> sonra buraya işlenir (bkz. AGENTS.md senkron kuralı).

---

## 1. Yorum Kararları (PDF'de açık olmayan, bizim seçimimiz)

| # | Karar Noktası | Bizim Seçimimiz | Savunma |
|---|---|---|---|
| 1 | Veri seti | SKAB + BATADAL | Ana PDF Bölüm III ve rubrik birebir bunu söylüyor. EK doküman içi boş şablon ("xx. Grup"). |
| 2 | BATADAL etiket sütunu | `ATT_FLAG` | BATADAL Training Dataset 2'nin resmi etiket adı. Faz 1 loader'ı fail-fast doğrular. README'de belirtilir. |
| 3 | Otomata karar granülaritesi | Window-level → sample-level broadcast | PDF örneği (Bölüm X.E) time_step başına tek karar üretiyor. DL ile aynı uzunlukta çıktı + McNemar uyumluluğu. |
| 4 | Anomaly threshold | Train path-prob dağılımının 5. percentile'ı | PDF "düşük olasılık → anomali" diyor, eşik vermiyor. Sabit (0.05) yanlış: window/alphabet değişince skala değişir. Percentile data-driven + parametre-bağımsız. Config'te değiştirilebilir. |
| 5 | Unseen senaryosu | **Doğal unseen** (PDF Bölüm VI.A birebir) | PDF: "Test sırasında sözlükte bulunmayan pattern'lar unseen kabul edilir." Doğal olarak test'te gerçekleşir. Sentetik unseen **opsiyonel ek analiz** olarak eklenir (rubrik 5 "analitik derinlik"). |
| 6 | BATADAL split anomalisi (fallback) | Supervised default; Faz 0 EDA train split'inde anomali bulamazsa unsupervised | Pratikte BATADAL TD2'de saldırılar zamana yayılmış, sorun beklenmiyor. Plan'da fallback hazır. |
| 7 | GRU dahil mi? | LSTM + 1D-CNN default; GRU zaman kalırsa | PDF "en az iki" → minimum karşılanıyor. GRU ek puan vermiyor ama analitik derinlik artırıyor. |
| 8 | Noise σ seviyesi | σ_ratio=0.10 default + {0.05, 0.20} ek seviye | PDF sadece "Gaussian noise" diyor. Üç seviye gürültü duyarlılık eğrisi üretir → rubrik 5. |
| 9 | PCA bileşen sayısı | Otomata için PC1 (zorunlu); DL'ler için **ham normalize sensörler** (PCA YOK) | PDF Bölüm IV PCA'yı otomata için zorunlu kılıyor; DL için "çok değişkenli durumda" diyor — yoruma açık. DL'i çok değişkenli besleyerek paradigma farkını (DL'in çok boyutlu öğrenme avantajı vs otomata'nın 1D kısıtı) açıkça gösteririz. Bilinçli tasarım. |

---

## 2. Kritik Tasarım Kararları (Risk Analizi Sonrası)

Bunlar PDF'de açıkça yazmıyor ama uygulama tutarlılığı için zorunlu:

- **Otomata karar granülaritesi: window-level → sample-level broadcast.** Otomata window başına karar üretir, window içindeki tüm sample'lara aynı etiket yayılır. DL (sample-level) ile apples-to-apples karşılaştırma + McNemar mümkün olur.
- **Anomaly threshold: train path probability dağılımının 5. percentile'ı** (default, config'te değiştirilebilir). Sabit sayı yanlış: window/alphabet değişince olasılık skalası değişir.
- **Path probability log-space hesaplanır.** Underflow önlenir. Raporda hem `log_prob` hem `exp(log_prob)` sunulur; kısa diziler için PDF örnek formatı korunur.
- **Laplace smoothing zorunlu:** `P(s_i → s_j) = (count + α) / (total + α × |observed_states|)`, default `α=1.0`. Sıfır transition probability yok. Sparse dict + lazy smoothing.
- **Sliding window `source_file` sınırını aşmaz.** SKAB'da farklı CSV'lerin birleşim noktasında window üretilmez (yapay pattern olur).
- **SKAB için `StratifiedGroupKFold`** (mümkünse, yoksa `GroupKFold`). Anomaly oranı fold'lar arası dengelenir. F1'de `zero_division=0`.
- **Unseen iki yorum birlikte raporlanır:** (a) doğal unseen rate, (b) sentetik unseen stress-test (config'te oran).
- **BATADAL supervised/unsupervised seçimi Faz 1 sonunda kesinleşir.** `ATT_FLAG` zaman dağılımı eğitimde anomali bırakmıyorsa unsupervised'a (autoencoder) düşülür.
- **Noise injection normalize sonrası.** Sigma her sensörün train std'sine oran (`sigma_ratios: [0.05, 0.10, 0.20]`, default 0.10).
- **SAX numerosity reduction kapalı.** Stride=1 ile time alignment korunur.
- **Levenshtein tie-breaking deterministik:** sözlük sorted list, eşit mesafede alfabetik ilk eleman.

---

## 3. Sonradan Eklenen Kararlar

<!-- Faz ilerledikçe yeni kararlar (ör. BATADAL supervised/unsupervised kesinleşmesi) buraya tarihiyle eklenir. -->

### FAZ 0 EDA bulguları (2026-06-02)

`notebooks/01_data_exploration.ipynb` çıktılarına dayanır (`results/tables/eda_summary.csv`):

- **BATADAL supervised yol fizibilitesi (Risk #8):** Training Dataset 2'de `ATT_FLAG ∈ {-999, 1}`
  ve **219 saldırı satırı (~%5.2)** var → eğitim setinde anomali kalıyor. Karar #6'daki
  **supervised default** geçerli; unsupervised fallback'e gerek yok. `-999` etiketsiz satırlar
  **normal (0)** kabul edilir; bu eşleme FAZ 1 loader'ında uygulanacak.
- **BATADAL PCA sınırlılığı (Risk #6):** Tüm sensörlerde PCA'da **PC1 = %20.3 (< %25)**.
  Otomata tek bileşenle çalıştığından bilgi kaybı riski var → README'ye sınırlılık notu eklendi.
  Karar #9 (DL'ler tüm sensörleri kullanır) bu kısıtı bilinçli olarak dengeler.
- **SKAB split stratejisi:** Dosya başına anomali oranı %31–40 aralığında (dengeli) →
  `StratifiedGroupKFold` sorunsuz uygulanabilir; sensörlerde NaN/Inf yok.

### BATADAL supervised kararı kesinleşti (2026-06-03)

FAZ 1 loader'ı + zaman sıralı %60/20/20 split gerçek veri üzerinde çalıştırıldı
(`src/data/batadal_loader.py` + `src/data/splits.py`). Toplam 4177 satır, 219 saldırı
(%5.24). Zaman sıralı bölme sonrası saldırı dağılımı:

| Blok | Saldırı | Satır |
|---|---|---|
| Train (ilk %60) | **102** | 2506 |
| Valid (%20) | 37 | 835 |
| Test (son %20) | 80 | 836 |

→ Eğitim split'inde **102 saldırı** kalıyor; **supervised yol kesinleşti** (Karar #6).
Unsupervised/autoencoder fallback'e gerek yok, `src/models/autoencoder.py` placeholder'ı
oluşturulmadı. `ATT_FLAG` binary eşlemesi: `1 → 1` (saldırı), `-999 → 0` (etiketsiz =
normal); `attack_value` config'ten okunur (`config/data/batadal.yaml`).

### DL sınıf ağırlıklandırma + BATADAL genelleme bulgusu (2026-06-04, FAZ 6)

**Karar:** DL modellerinin eğitiminde `class_weight: balanced` (sklearn formülü
`n / (n_classes × count_c)`) **config'ten** uygulanır (default açık; `none` ile kapatılır).
Gerekçe: BATADAL %5 anomali → ağırlıksız CrossEntropy "hep normal" diyerek çökebilir;
ağırlıklandırma dengesizliği metodolojik olarak ele aldığımızı belgeler.

**Bulgu (raporda kullanılacak, model-agnostik kanıtla):** Class weighting tek başına
BATADAL'da F1'i kurtarmadı. `scripts/investigate_batadal.py` (RandomForest ayrılabilirlik):
- **train→test F1=0.000** (DL değil, RandomForest de) → bug değil.
- **test-içi 5-fold CV F1=0.825** → sinyal var, veri random değil.
- train-saldırı vs test-saldırı özellik **cosine ≈ 0 (dik)** → farklı saldırı tipleri.
Yani sorun dengesizlik değil **genelleme**: BATADAL zaman-sıralı test penceresindeki
saldırılar train'dekilerden farklı tip; supervised DL gördüğü imzaları ezberleyip
yeni saldırılara genelleyemiyor. Otomata normal-davranış geçiş olasılığını modelleyip
düşük olasılıklı sapmaları işaretlediği için yeni saldırılara genelliyor (F1≈0.14).
Yan-sonuç: BATADAL aslında **semi-supervised novelty detection** problemi; DL'in adil
rakibi argmax-supervised değil **autoencoder (reconstruction-error)** olurdu (Risk #8
fallback'i; train'de saldırı *var* ama *transfer olmuyor* → karar nüanslanır).

→ Raporda: "Dengesizliği `class_weight=balanced` ile ele aldık; buna rağmen DL, BATADAL'ın
non-stationary temporal split'inde genelleyemedi (F1≈0). Bu, normal-modelleyen yorumlanabilir
otomatanın bu senaryodaki **dayanıklılık avantajını** gösterir." SKAB'da (dengeli, stationary)
DL beklendiği gibi güçlü (0.82–0.86) → DL implementasyonu doğru, sorun veri/split doğasında.

### BATADAL CSV format kuirki (2026-06-03)

Gerçek BATADAL dağıtımında virgülden sonra boşluk var (` L_T1`, ` 1.1`) ve sütun
adlarında baştaki boşluk bulunuyor. Loader `skipinitialspace=true` (config) + sütun
adı strip ile bunu temizler. Bu sorun TDD ile (`test_batadal_no_nan_in_sensors_after_ffill`)
yakalandı.

### Otomata parametre duyarlılığı bulgusu (2026-06-06)

`scripts/run_param_sweep.py` ile window ∈ {3,4,5,6} × alphabet ∈ {3,4,5,6} (16 kombinasyon)
× 2 veri seti × 3 seed koşuldu (`results/tables/param_sweep_full.csv` + heatmap'ler).
Gözlemler:

- **window × alphabet ↑ → state sayısı (sözlük |V|) hızla büyür** (BATADAL: 27 → 158+;
  SKAB: yüzlerce → ~3885). Buna karşılık **transition density (gözlenen/|V|²) düşer**
  (geçişler seyrekleşir) — büyük sözlükte çoğu geçiş tek sefer görülür.
- **En iyi F1'ler büyük window/alphabet'te** (SKAB w=6,a=6 → F1≈0.29; BATADAL w=6,a=3 →
  F1≈0.17). Daha ince sembolizasyon ayrımı artırıyor; ama sözlük büyüdükçe unseen
  riski ve seyreklik artar (bias-variance dengesi). Otomata mutlak F1'leri düşük kalıyor
  (1D PC1 kısıtı + BATADAL genelleme sorunu — yukarıdaki maddeler).
- Baseline (Aşama 1) sabit window=4, alphabet=3 makul bir orta nokta; sweep bunu
  bağlamlandırır. README'ye heatmap'ler + "parametre büyüdükçe ayrım↑ ama seyreklik↑"
  yorumu girer. State diagram örneği `results/figures/state_diagram_best.png`.
