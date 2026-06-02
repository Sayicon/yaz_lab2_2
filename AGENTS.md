# AGENTS.md — YazLab II · Proje 2

> **⚠️ AGENT KURALI:** Herhangi bir adımı tamamladığında, bir karar verdiğinde veya dosyada değişiklik yaptığında **bu AGENTS.md dosyasını güncelle**. İlgili checkbox'ı işaretle (`- [x]`), gerekirse not düş. Bu dosya projenin tek source of truth'udur.
>
> **📁 DETAY PLANLAR `docs/` DİZİNİNDE:** Klasör yapısı, mimari ilkeleri, kritik tasarım kararları, deney matrisi ve yorum kararları bu dosyayı şişirmemek için `docs/` altına ayrıldı (bkz. [Dokümantasyon Dizini](#dokümantasyon-dizini-docs)). **Halüsinasyonu azaltmak için:** bu konulardan birinde işlem yapmadan önce ilgili `docs/*.md` dosyasını **açıp oku** — ezbere/tahminle hareket etme.
>
> **🔄 SENKRON KURALI:** Bu beş konudan birinde bir değişiklik gerekiyorsa (evdeki hesap çarşıya uymadı, yani plan uygulamayla çelişti; ya da yeni bir dosya/modül/karara ihtiyaç doğdu) → ajanın yapması gereken **ilk iş**, ilgili plan dosyasını (`docs/…md`) açmak ve gerekli değişikliği orada yapmaktır. AGENTS.md'deki özet ile `docs/` içeriği **her zaman tutarlı** kalmalıdır.
>
> **💾 COMMIT KURALI:** Commit atmadan önce **mutlaka kullanıcıya sorulur**; onay geldikten sonra commit ve ardından gelen işler (push, log kaydı vb.) yapılır. Kullanıcı onaylamadan commit atılmaz.

---

## Dokümantasyon Dizini (docs/)

AGENTS.md'yi okunur tutmak için aşağıdaki bölümler ayrı dosyalara taşındı. İlgili konuda çalışırken **önce bu dosyayı oku**, değişiklik gerekiyorsa **bu dosyada güncelle** (ardından AGENTS.md özetini tutarlı kıl):

| Konu | Dosya | İçerik |
|---|---|---|
| Klasör Yapısı | [docs/klasor-yapisi.md](docs/klasor-yapisi.md) | Tam dizin ağacı (config, src, tests, notebooks, outputs, results, data, test-logs). |
| Mimari İlkeleri | [docs/mimari-ilkeleri.md](docs/mimari-ilkeleri.md) | Hard-coded yasağı, pipeline modülerliği, data leakage önleme, reproducibility, TDD, OOP+SOLID. |
| Kritik Tasarım Kararları | [docs/kritik-tasarim-kararlari.md](docs/kritik-tasarim-kararlari.md) | Risk analizi sonrası zorunlu kararlar (granülarite, threshold, log-space, Laplace, window boundary vb.). |
| Deney Matrisi | [docs/deney-matrisi.md](docs/deney-matrisi.md) | İki aşamalı tasarım, ~216 run boyut kontrolü. |
| Yorum Kararları | [docs/yorum-kararlari.md](docs/yorum-kararlari.md) | PDF'de açık olmayan 9 noktada akademik yorumumuz + savunma. |
| Faz Yedekleri | [docs/faz-yedekleri.md](docs/faz-yedekleri.md) | Faz arşivi: commit sonrası kısaltılan adımların tam hali + sade anlatım burada birikir (silinmez). |

> **📄 Subject PDF'leri:** `docs/yazlab2_v3.pdf` (ana) ve `docs/yazlab2-EK.pdf` (ek), hocanın ödev metinleridir. Bu plan zaten onlardan analiz edilerek üretildi. **Gerçekten yanıt bulunamayan bir soru olmadıkça açılmaz.** Detay: [docs/klasor-yapisi.md](docs/klasor-yapisi.md).

---

## Proje Özeti

Kocaeli Üniversitesi BSM YazLab II kapsamında geliştirilen bu proje, zaman serisi verileri üzerinde **iki farklı modelleme paradigmasını** sistematik olarak karşılaştırır:

1. **Black-box derin öğrenme modelleri** — yüksek doğruluk, sınırlı yorumlanabilirlik (LSTM, 1D-CNN, opsiyonel GRU).
2. **Olasılıksal otomata tabanlı sembolik model** — PAA + SAX + sliding window ile state çıkarımı, transition probability tabanlı karar verme, **tam açıklanabilir**.

Proje, bu modelleri iki anomali tespiti veri seti (**SKAB** ve **BATADAL**) üzerinde üç senaryoda (orijinal · Gaussian gürültülü · unseen pattern) test eder. Çıktı sadece performans tablosu değil; her kararın **olasılıksal gerekçesini** (state geçişleri, path probability, confidence skoru) JSON formatında üreten bir **açıklanabilirlik modülüdür**.

---

## Veri Seti Notu (PDF Tutarsızlığı — Karar Verildi)

- **Ana PDF (`yazlab2_v3.pdf`)** → SKAB + BATADAL kullanılacak (rubrikte de aynı, Bölüm III'te birebir).
- **EK rapor örneği (`yazlab2-EK.pdf`)** → tablolarda SWAT/WADI/BATADAL geçiyor; bu **jenerik bir tablo şablonu** ("xx. Grup", "04.04.2026" ile içi boş bırakılmış). Ana PDF otorite kabul edilmiştir.
- Hocaya soru kanalı yok → bu karar bizim akademik yorumumuz ve sunumda savunulur.

---

## Teknoloji Yığını

| Bileşen | Teknoloji | Gerekçe |
|---|---|---|
| Dil | Python 3.11 | Tüm ML/otomata kütüphaneleri Python ekosisteminde |
| DL Framework | PyTorch 2.x | Esnek, eğitim döngüsü açık, GPU/CPU geçişi temiz |
| Klasik ML | scikit-learn | StandardScaler, PCA, GroupKFold, metric'ler |
| Zaman serisi | pyts | PAA + SAX implementasyonu hazır, doğrulanmış |
| Sembolik mesafe | python-Levenshtein | C-tabanlı, hızlı edit-distance |
| Otomata viz | networkx + graphviz | State diagram çıkarımı |
| Config | Hydra (omegaconf) | PDF'nin "merkezi config + hard-coded yasak" şartı |
| Deney takibi | Hydra `outputs/` + CSV/JSON | Bağımlılıksız, GitHub'a commit edilebilir |
| Test | pytest | Levenshtein unit testleri PDF'de zorunlu |
| Görselleştirme | matplotlib + seaborn | Heatmap, ROC, parametre duyarlılığı |
| İstatistiksel test | scipy.stats | Wilcoxon, McNemar |
| Veri | pandas + numpy | Standart |
| Ortam | Conda env (`environment.yml`) | Lokal + Colab uyumlu |
| Versiyon kontrolü | Git + GitHub | Düzenli commit zorunlu |

---

## Geliştirme Ortamı Stratejisi

**Hibrit:** Lokal hızlı geliştirme + Colab T4 full deney.

- **Lokal (Kerem'in RTX 3050 laptop):**
  - Tüm kod yazımı, debug, unit testler.
  - Küçük epoch (5–10) ile sanity check.
  - Otomata pipeline (CPU-yeterli) tamamen burada koşar.
- **Colab T4:**
  - Final deney matrisi: 5 seed × 3 senaryo × DL modelleri × param grid.
  - `notebooks/run_experiments.ipynb` ile tek hücreden tetiklenir.
  - Sonuçlar Drive'a + repoya commit'lenir.

`config/device.yaml`'da `device: auto` ile her iki ortam transparan desteklenir.

---

## Klasör Yapısı

Tam dizin ağacı ayrı dosyada: **[docs/klasor-yapisi.md](docs/klasor-yapisi.md)**. Özet: `config/` (tüm Hydra parametreleri), `src/` (data · models · automata · explainability · evaluation · experiments), `tests/` (TDD — önce yazılır), `notebooks/`, `outputs/` (Hydra, gitignore), `results/` (commit'lenen final çıktılar), `data/` (ham veri, gitignore), `test-logs/` (faz pytest çıktıları).

> Yeni dosya/modül/dizin eklerken veya yapı değiştiğinde **önce [docs/klasor-yapisi.md](docs/klasor-yapisi.md)'yi aç ve güncelle.**

---

## Mimari İlkeleri

Tam liste ayrı dosyada: **[docs/mimari-ilkeleri.md](docs/mimari-ilkeleri.md)**. Özet ilkeler: **hard-coded yasak** (tüm değerler `config/*.yaml`), **pipeline modülerliği**, **data leakage önleme** (yalnızca train'de `fit`), **reproducibility** (sabit seed listesi + deterministik flag'ler), **TDD zorunlu** (her fazda A: test → B: uygulama), **OOP + SOLID** (`BaseModel` interface + strategy pattern).

### Kritik Tasarım Kararları (Risk Analizi Sonrası)

Risk analizi sonrası alınan, PDF'de açıkça yazmayan ama uygulama tutarlılığı için zorunlu kararların tam listesi ve gerekçeleri ayrı dosyada: **[docs/kritik-tasarim-kararlari.md](docs/kritik-tasarim-kararlari.md)** (ayrıca `DECISIONS.md`). Kapsadığı konular: karar granülaritesi (window→sample broadcast), anomaly threshold (5. percentile), log-space path probability, Laplace smoothing, window `source_file` sınırı, StratifiedGroupKFold, unseen senaryosu, BATADAL supervised/unsupervised fallback, noise injection, SAX numerosity reduction, Levenshtein tie-break.

> Bu kararlardan birini değiştirir veya yeni karar eklersen **önce [docs/kritik-tasarim-kararlari.md](docs/kritik-tasarim-kararlari.md)'yi aç ve güncelle**, gerekçeyi `DECISIONS.md`'ye işle.

---

## Geliştirme Kuralları

- Her commit mantıklı ve açıklayıcı olmalı. Her iki üye eşit commit yükü taşımalı (eski projedeki 11–11 dengesi hedef).
- Branch stratejisi: Branch yönetimi kullanıcılar tarafından elle yapılır; faz sonunda push edilir.
- **Test logları:** Her fazın B kısmı bittiğinde `pytest -v` çıktısı `test-logs/faz-N.txt`'ye kaydedilip commit'lenir.
- Rapor README.md olarak GitHub'da Markdown + Mermaid ile yazılır (FAZ 8'de toplu).
- Yorum gerektiren tasarım kararları `DECISIONS.md`'de gerekçeleriyle saklanır (sunum savunması için).
- İletişim dili: Kullanıcıya bir iş tamamlandığında **sade, herkesin anlayacağı bir dille** açıklama yapılır (bkz. Commit & Faz Akışı, madde 5).

### Commit & Faz Akışı (ZORUNLU)

Her fazda şu sıra izlenir. **Adımlar atlanmaz.**

**1) Faz başlamadan — yedek al.** Faza başlamadan önce, o fazın AGENTS.md'deki tüm maddeleri (A + B) olduğu gibi [docs/faz-yedekleri.md](docs/faz-yedekleri.md) dosyasına **eklenir** (silme yok, hep en alta eklenir). Bu, ileride kısaltılacak adımların tam halini arşivler.

**2) Commit öncesi onay zorunlu.** Ajan commit atmadan **önce kullanıcıya sorar.** Onay gelmeden commit/push yapılmaz. Onay sonrası commit ve ardı arkasına gelen işler (push, log kaydı, AGENTS.md güncelleme) yapılır.

**3) Commit mesajı kuralı (ÖNEMLİ).** Commit başlıkları ve gövdeleri **doğal, insan eliyle yazılmış gibi** olmalı:
   - ❌ `Co-Authored-By: Claude` / `Generated with Claude` / herhangi bir AI/asistan imzası **YAZILMAZ**.
   - ❌ Mesajda "faz", "FAZ N", "agent", "ajan", "otomatik üretildi", "plan adımı" gibi ifadeler **geçmez**. Projenin AI/"vibe coded" olduğunu sezdirecek hiçbir iz bırakılmaz.
   - ✅ Bunun yerine yapılan işe odaklı, normal geliştirici diliyle mesajlar (örn. `add SKAB loader with source_file metadata`, `fix window boundary handling`, `add transition matrix tests`). Konu/modül adı kullanılabilir, faz numarası değil.

**4) Commit sonrası — context kısalt + versiyon notu.** Commit atıldıktan **hemen sonra**:
   - O fazın AGENTS.md'deki **tamamlanan adımları (checkbox'lar) silinir**, yerine **yapılan işin kısa bir özeti** yazılır. Böylece AGENTS.md zamanla kısalır, güncel ve okunur kalır. (Silinen tam hal zaten 1. adımda yedeklendi.)
   - Commit'in atıldığı fazın/başlığın **altına**, atılan commit'in kısa hash'i ve artan bir **versiyon numarası** not düşülür. Format: `📌 Commit: \`<kısa-hash>\` · v<N>` (versiyon her commit'te bir artar: v1, v2, …).

**5) Sade anlatım.** Verilen iş tamamlandıktan sonra ajan, yaptığını **bir çocuğa anlatır gibi** basit bir dille özetler. Kullanıcının bilmediğini varsaydığı teknik terim varsa, o terimi **kullanmadan önce kısaca açıklar**. Bu sade özet hem kullanıcıya sunulur hem de [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye eklenir.

---

## Deney Matrisi (Boyut Kontrolü)

Detay ayrı dosyada: **[docs/deney-matrisi.md](docs/deney-matrisi.md)**. Özet: **iki aşamalı tasarım** — Aşama 1 baseline (sabit param, 120 run) + Aşama 2 otomata param sweep (4×4 grid, 96 run) = **toplam ≈ 216 run** (~10 saat T4 compute). Matris boyutu/seed/senaryo değişirse **önce [docs/deney-matrisi.md](docs/deney-matrisi.md)'yi güncelle.**

---

## Fazlar

---

### FAZ 0 — Proje İskeleti & Veri Seti Doğrulama
**Sorumlu: Kerem**

#### A — Testler (önce commit'le)
- [ ] `tests/test_environment.py`: PyTorch import + CUDA available kontrolü (varsa).
- [ ] `tests/test_data_paths.py`: `data/skab/` ve `data/batadal/` klasörlerinin varlığını ve beklenen dosya sayısını doğrula (fail-fast).
- [ ] **Testleri commit'le.**

#### B — Uygulama
- [ ] Repo oluştur, klasör iskeletini yukarıdaki yapıya göre kur.
- [ ] `environment.yml` ve `requirements.txt` yaz (PyTorch, scikit-learn, pyts, hydra-core, python-Levenshtein, pytest, networkx, matplotlib, seaborn, scipy).
- [ ] `.gitignore`: `outputs/`, `data/`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.hydra/`.
- [ ] SKAB ve BATADAL verilerini indir, `data/` altına yerleştir. README'ye indirme talimatı + dosya hash kontrol script'i yaz.
- [ ] **Minimal Hydra sanity test:** 3-satır `@hydra.main` ile config yükleme + override → tek hücrede çalıştığını doğrula. (Hydra learning curve sorununu erkenden tespit et; tıkanırsa fallback pure argparse+YAML.)
- [ ] `config/config.yaml` iskeletini kur (Hydra defaults list ile).
- [ ] **EDA sanity notebook** (`notebooks/01_data_exploration.ipynb`) — bu **karar verici**, sadece keşif değil:
  - SKAB: dosya başına satır sayısı, anomaly oranı tablosu (StratifiedGroupKFold için fizibilite).
  - SKAB: sensör değişkenlerinde NaN/Inf kontrolü.
  - BATADAL: `ATT_FLAG` zaman ekseninde dağılım grafiği → eğitim setinde anomali kalıyor mu? (Risk #8)
  - BATADAL: tüm sensörlerde PCA fit → PC1'in cumulative explained variance ratio'sunu yazdır (Risk #6). Eğer PC1 < %25 → README'ye sınırlılık notu girer.
  - Çıktı: `results/figures/eda_batadal_attflag_timeline.png`, `results/tables/eda_summary.csv`.
- [ ] `DECISIONS.md` oluştur: yukarıdaki "Yorum Kararları" tablosunu buraya kopyala. Bu dosya sunum savunması için her zaman elde olacak; yeni karar gerekirse buraya eklenir.
- [ ] Testleri çalıştır → `test-logs/faz-0.txt` olarak kaydet ve commit'le.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.

---

### FAZ 1 — Veri Yükleme & Ön İşleme
**Sorumlu: Efe**

#### A — Testler (önce commit'le)
- [ ] `test_data_loaders.py`: SKAB loader → `source_group ∈ {valve1, valve2}` ve `source_file` doldurulmuş, `anomaly` sütunu binary.
- [ ] `test_data_loaders.py`: SKAB loader → `datetime`, `changepoint`, `source_group`, `source_file` model girdisinde **yok** (PDF açıkça yasaklıyor).
- [ ] `test_data_loaders.py`: SKAB sensör sütunlarında NaN/Inf yok (loader temizliyor).
- [ ] `test_data_loaders.py`: BATADAL loader → sadece `Training Dataset 2` yüklü, zaman bilgisi modele girmiyor, NaN handling (ffill veya dropna config'te).
- [ ] `test_preprocessing.py`: Normalize `fit_transform` train'de, `transform` valid/test'te. Test verisinin mean/std'si train scaler'a göre.
- [ ] `test_preprocessing.py`: PCA → `n_components=1` (otomata için), train'de fit, transform her yerde.
- [ ] `test_data_leakage.py`: scaler/PCA mock'la → `fit()` çağrılarında **sadece** train verisi argüman olarak görünüyor, valid/test asla. Aksi durumda test fail.
- [ ] `test_splits.py`: SKAB GroupKFold → aynı `source_file` aynı anda train+test'te yok.
- [ ] `test_splits.py`: SKAB StratifiedGroupKFold (varsa) → fold'lar arası anomaly oranı varyansı düşük.
- [ ] `test_splits.py`: BATADAL temporal split → %60/20/20, sıra korunmuş (timestamp monoton), split sınırında veri tekrarı yok.
- [ ] `test_window_boundary.py`: Sliding window üretimi `source_file` sınırını **aşmıyor**. İki dosya concat edildiyse, dosya değişim noktasında pencere yok.
- [ ] `test_noise.py`: Gaussian noise `sigma_ratio × train_std` ile uygulanıyor, normalize **sonrası**.
- [ ] **Testleri commit'le.**

#### B — Uygulama
- [ ] `src/data/skab_loader.py`: valve1 + valve2 klasörlerini concat, `source_group`/`source_file` ekle, sensör sütunlarını ayır, NaN sanity check.
- [ ] `src/data/batadal_loader.py`: Training Dataset 2 oku, etiket sütununu tespit et (büyük olasılıkla `ATT_FLAG`, README'ye not düş), zaman sıralı, NaN ffill.
- [ ] **BATADAL supervised/unsupervised kararı:** Faz 0 EDA çıktısına bak. Eğer eğitim split'inde anomali kalmıyorsa → unsupervised branch'i hazırla (autoencoder-tabanlı, ayrı `src/models/autoencoder.py` placeholder + `DECISIONS.md`'ye karar olarak yazılır). Kalıyorsa supervised devam.
- [ ] `src/data/preprocessing.py`: `Normalizer` ve `PCAReducer` sınıfları — `fit(train)`, `transform(X)` interface'i.
- [ ] `src/data/splits.py`: `skab_stratified_groupkfold(n_splits=5)` (fallback `GroupKFold`), `batadal_temporal_split(0.6, 0.2, 0.2)`, `windowed_view(X, source_file, window_size)` — dosya sınırını saygılı.
- [ ] `src/data/noise.py`: `add_gaussian_noise(X, sigma_ratio, train_std)` — config'ten sigma_ratio.
- [ ] Testleri çalıştır → `test-logs/faz-1.txt`.
- [ ] **AGENTS.md'yi güncelle (BATADAL supervised/unsupervised kararı dahil).**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.

---

### FAZ 2 — Otomata Pipeline (Çekirdek)
**Sorumlu: Kerem**

#### A — Testler (önce commit'le)
- [ ] `test_paa_sax.py`: PAA → bilinen sinyalde beklenen segment ortalamaları.
- [ ] `test_paa_sax.py`: SAX `strategy=normal` → alphabet_size=3 ile sonuç sadece `{a,b,c}` içinden, gauss quantile bölgeleri.
- [ ] `test_paa_sax.py`: SAX breakpoint'leri **train verisinden** öğreniliyor, test verisi görmüyor (leakage testi).
- [ ] `test_paa_sax.py`: Sliding window → window=4, stride=1 ile N-3 pattern üretiliyor; `source_file` sınırı korunuyor.
- [ ] `test_paa_sax.py`: Numerosity reduction kapalı (config kontrol).
- [ ] `test_transition_matrix.py`: Bilinen pattern dizisinde transition probability manuel hesapla, eşleştir.
- [ ] `test_transition_matrix.py`: Laplace smoothing → sıfır olasılık yok (`α=1.0` ile minimum prob var).
- [ ] `test_transition_matrix.py`: Row sums = 1.0 (her state'ten çıkış olasılıkları toplamı, tolerans 1e-9).
- [ ] `test_transition_matrix.py`: Sparse dict storage → bellek `O(observed_transitions)`, dense matrix değil.
- [ ] `test_transition_matrix.py`: Log-space hesap → `log_prob` numerik olarak `log(prob)` ile eşit (1e-9 tolerans).
- [ ] `test_unseen_handler.py`: **PDF'de zorunlu.** "adc" pattern'ı, sözlükte {abc, abd, xyz} varken → "abc" döner (distance=1).
- [ ] `test_unseen_handler.py`: Aynı distance'ta iki aday → deterministik tie-breaking (alfabetik ilk). Sorted list olarak tutulan sözlük garanti.
- [ ] `test_unseen_handler.py`: Aynı input, farklı Python session → aynı output (set iteration determinism).
- [ ] `test_unseen_handler.py`: Boş sözlük → anlamlı exception.
- [ ] `test_classifier.py`: Sequence path probability → log-space çarpım, underflow yok (1000-step sequence test).
- [ ] `test_classifier.py`: Anomaly threshold → train path prob dağılımının 5. percentile'ı, config override edilebilir.
- [ ] **Testleri commit'le.**

#### B — Uygulama
- [ ] `src/automata/paa.py`: pyts.approximation.PiecewiseAggregateApproximation wrapper.
- [ ] `src/automata/sax.py`: pyts.approximation.SymbolicAggregateApproximation wrapper (`strategy=normal`). Sözlüğü (train'de görülen unique pattern set'i) sorted list olarak sakla. Breakpoint'ler train-fit.
- [ ] `src/automata/pattern_extractor.py`: SAX string'inden window'lu pattern stream; `source_file` boundary saygılı (pencere dosya sınırını aşamaz). Numerosity reduction config'ten (default False).
- [ ] `src/automata/transition_matrix.py`: `fit(pattern_stream)` → **sparse dict** `{from_state: {to_state: count}}` + Laplace α config'ten. `transition_prob(from, to)` lazy probability döndürür (smoothing dahil). `log_transition_prob(from, to)` log-space.
- [ ] `src/automata/unseen_handler.py`: `map_to_nearest(unknown_pattern, sorted_known_list)` — Levenshtein, deterministik tie-break.
- [ ] `src/automata/classifier.py`: `predict(sequence)` window-level kararlar → sample-level broadcast. Path probability log-space. Threshold train percentile'ından gelir.
- [ ] Testleri çalıştır → `test-logs/faz-2.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.

---

### FAZ 3 — Derin Öğrenme Modelleri
**Sorumlu: Efe**

#### A — Testler (önce commit'le)
- [ ] `test_dl_models.py`: LSTM forward pass → çıktı şekli `(batch, n_classes)`.
- [ ] `test_dl_models.py`: 1D-CNN forward pass → aynı şekilde.
- [ ] `test_dl_models.py`: Fixed seed (42) ile iki kez eğit → aynı validation loss (reproducibility — `cudnn.deterministic=True`).
- [ ] `test_dl_models.py`: Early stopping → patience=5, val_loss 5 epoch düşmezse durur.
- [ ] `test_dl_models.py`: Sequence window mantığı → input shape `(batch, seq_len, features)` doğru, window `source_file` boundary'ye saygılı.
- [ ] `test_dl_models.py`: NaN/Inf guard → loss NaN olursa training durur, anlamlı hata mesajı.
- [ ] `test_dl_models.py`: Checkpoint save/load → model state_dict diske yazılıyor, yüklendiğinde aynı prediction veriyor.
- [ ] **Testleri commit'le.**

#### B — Uygulama
- [ ] `src/models/base.py`: `BaseModel` ABC — `fit`, `predict`, `predict_proba`, `save`, `load`.
- [ ] `src/models/lstm.py`: 2-katmanlı LSTM + linear head. Hyperparam'lar config'ten (hidden_size, num_layers, dropout, learning_rate).
- [ ] `src/models/cnn1d.py`: Conv1D + BatchNorm + ReLU + MaxPool + linear head. Hyperparam'lar config'ten.
- [ ] `src/models/gru.py`: **Opsiyonel** — LSTM'in karşılığı. PDF "en az iki" diyor, üçüncü model bonus.
- [ ] `src/models/dl_trainer.py`: Ortak training loop. Inputs: model, train_loader, val_loader, config. Outputs: trained model + history (loss/metric per epoch). Seed setter + early stopping + AdamW + **NaN/Inf guard** (loss NaN ise raise) + **checkpoint** (her epoch en iyi val loss model state'i kaydet).
- [ ] Testleri çalıştır → `test-logs/faz-3.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.

---

### FAZ 4 — Açıklanabilirlik Modülü
**Sorumlu: Kerem**

#### A — Testler (önce commit'le)
- [ ] `test_explainability.py`: `DecisionTrace` çıktısı JSON şemasına uyuyor (time_step, state, pattern, status, mapped_to, probability, log_probability, decision alanları zorunlu; PDF formatı + log_prob bonus).
- [ ] `test_explainability.py`: Bilinen pattern → `status=seen`, `mapped_to` field'ı null.
- [ ] `test_explainability.py`: Bilinmeyen pattern → `status=unseen`, `mapped_to` doğru.
- [ ] `test_explainability.py`: Path probability = transition'ların çarpımı (manuel hesaba eşit, log-space üzerinden hesap doğrulandı).
- [ ] `test_explainability.py`: Window-level karar → sample-level broadcast (DL ile aynı uzunlukta çıktı).
- [ ] `test_confidence.py`: Confidence skoru tanımı (path prob veya path prob percentile rank) config'te.
- [ ] `test_confidence.py`: Düşük olasılık → "Low", yüksek → "High" (eşik config'te).
- [ ] **Testleri commit'le.**

#### B — Uygulama
- [ ] `src/explainability/decision_trace.py`: `trace(sequence, automata) → List[Dict]` her time step için PDF'deki JSON formatında (+ log_prob ek alanı).
- [ ] `src/explainability/confidence.py`: Confidence score + Low/Medium/High etiketi. Hem raw path prob, hem train dağılımındaki percentile rank.
- [ ] `src/explainability/visualizer.py`: 
  - State diagram (networkx → graphviz, top-N en yoğun state — full diagram okunamaz olabilir, top 20-30 state alınır).
  - Transition probability heatmap (matplotlib, top-N × top-N).
  - Karar trace'inin görsel timeline'ı (opsiyonel).
- [ ] `src/explainability/counterfactual.py`: **Opsiyonel bonus.** "Pattern X yerine Y olsaydı path prob nasıl değişirdi?" → alternatif senaryolar.
- [ ] Örnek karar çıktısı `results/decisions_samples/` altına JSON olarak kaydet (en az 5 örnek: 2 seen normal, 2 seen anomaly, 1 unseen).
- [ ] Testleri çalıştır → `test-logs/faz-4.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.

---

### FAZ 5 — Deney Pipeline'ı & Hydra Entegrasyonu
**Sorumlu: Efe (ortak — bu glue layer)**

#### A — Testler (önce commit'le)
- [ ] `test_experiments.py`: `run_single` çağrısı → metrics dict, decisions list, config saved.
- [ ] `test_experiments.py`: Aynı config + aynı seed → aynı sonuç (reproducibility).
- [ ] `test_experiments.py`: Hydra multirun (2 seed × 1 model) → 2 output klasörü.
- [ ] `test_experiments.py`: **Resume mantığı** — aynı config için `metrics.json` varsa run skip ediliyor (Colab timeout fallback).
- [ ] `test_experiments.py`: Prediction'lar `(source_file, row_index)` ile indekslenmiş, McNemar için sample alignment garantili.
- [ ] `test_metrics.py`: Accuracy/Precision/Recall/F1 → scikit-learn referans değerleriyle eşleşiyor, `zero_division=0`.
- [ ] `test_statistical_tests.py`: Wilcoxon → bilinen iki dağılımda doğru p-value.
- [ ] `test_statistical_tests.py`: McNemar → bilinen 2x2 contingency table'da doğru çıktı.
- [ ] `test_unseen_synthesizer.py`: Sentetik unseen pattern üretimi (test pattern'larının %X karakteri permüte edilir) deterministik (seed ile).
- [ ] **Testleri commit'le.**

#### B — Uygulama
- [ ] `src/experiments/run_single.py`: Hydra @main entry. Akış: load → split → preprocess → train → evaluate → explain → save. Eğer `metrics.json` zaten varsa **skip** (resume).
- [ ] `src/experiments/run_matrix.py`: Hydra multirun script — `python run_matrix.py -m model=lstm,cnn1d,automata seed=42,123,2026,7,999 scenario=original,noise,unseen`.
- [ ] `src/data/unseen_synthesizer.py`: `synthesize_unseen(pattern_stream, corruption_rate, seed)` → sentetik unseen pattern stream (Risk #5'in Yorum B).
- [ ] `src/evaluation/metrics.py`: Tüm metric'ler tek interface, `zero_division=0`, NaN'i 0'a çek + log uyarısı.
- [ ] `src/evaluation/statistical_tests.py`: Wilcoxon (paired, model-vs-model F1 across seeds) + McNemar (prediction-level disagreement, sadece BATADAL test set'inde).
- [ ] `src/evaluation/reporters.py`: Sonuçları `results/tables/` altına CSV (mean ± std). README için Markdown tablo üretici. Predictions `parquet` formatında (source_file, row_index indeksli).
- [ ] Sanity run: 1 seed × 1 model × 1 senaryo → end-to-end çalışıyor mu?
- [ ] Testleri çalıştır → `test-logs/faz-5.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.

---

### FAZ 6 — Tam Deney Matrisi (Aşama 1: Baseline)
**Sorumlu: Efe (run) + Kerem (analiz)**

#### A — Testler (önce commit'le)
- [ ] `test_full_pipeline.py`: SKAB + LSTM + 1 fold + 1 seed → tam pipeline error-free çalışıyor.
- [ ] `test_full_pipeline.py`: BATADAL + Automata + 1 seed → aynı.
- [ ] **Testleri commit'le.**

#### B — Uygulama
- [ ] **Aşama 1 baseline matrix** (window=4, alphabet=3):
  - 2 veri seti × {LSTM, 1D-CNN, GRU?, Automata} × {original, noise_σ0.10, unseen_natural, unseen_synthetic} × 5 seed.
  - Default rapor: noise σ_ratio=0.10. Ek olarak {0.05, 0.20} ile mini noise sensitivity curve (1 model, 1 veri seti) → README için ek görsel.
- [ ] Lokal: küçük matrix sanity (1 seed × her şey).
- [ ] Colab T4: full run, `outputs/<timestamp>/`'lar Drive'a senkronize edilir, sonra commit'lenir. **Resume mantığı aktif** (Faz 5'te yazıldı).
- [ ] `results/tables/baseline_f1.csv`, `results/tables/baseline_full_metrics.csv` oluştur.
- [ ] Confusion matrix'ler (her model × veri seti × senaryo) `results/figures/`'a.
- [ ] PR eğrileri (anomali detection için PR ROC'tan daha bilgilendirici — sınıf dengesizliği var). ROC da ek olarak.
- [ ] Wilcoxon: model çiftleri arası F1 karşılaştırması (SKAB için fold F1'leri, BATADAL için seed F1'leri).
- [ ] McNemar: model çiftleri arası prediction-level karşılaştırma (BATADAL test set'inde — temiz tek split olduğu için).
- [ ] Doğal unseen rate raporu: test setinde sözlük dışı pattern oranı (veri seti × parametre kombinasyonu).
- [ ] Testleri çalıştır → `test-logs/faz-6.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.

---

### FAZ 7 — Parametre Duyarlılığı (Aşama 2)
**Sorumlu: Kerem**

#### A — Testler (önce commit'le)
- [ ] `test_param_sweep.py`: Sweep config'i okunuyor, beklenen kombinasyon sayısı üretiliyor (4×4=16).
- [ ] **Testleri commit'le.**

#### B — Uygulama
- [ ] window ∈ {3,4,5,6} × alphabet ∈ {3,4,5,6} × 2 veri seti × 3 seed × 1 senaryo (orijinal).
- [ ] Her kombinasyon için: F1, state sayısı, transition density (non-zero/total).
- [ ] Heatmap'ler:
  - F1 (window × alphabet) — SKAB ve BATADAL ayrı.
  - State count (window × alphabet).
  - Transition density (window × alphabet).
- [ ] Otomata state diagram örneği (en iyi config için) → `results/figures/state_diagram_best.png`.
- [ ] README için parametre etkisi yorumu (ham veriden).
- [ ] Testleri çalıştır → `test-logs/faz-7.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.

---

### FAZ 8 — Rapor (README.md) & Son Kontroller
**Sorumlu: Efe**

- [ ] `README.md` toplu yazımı. Bölümler:
  1. Proje özeti + motivasyon.
  2. Veri setleri (SKAB + BATADAL açıklama, kullanılan klasör/sütunlar).
  3. Veri ön işleme (normalize, PCA, leakage önleme).
  4. Modeller (DL'ler + otomata, Mermaid pipeline diyagramı).
  5. Açıklanabilirlik modülü (örnek JSON çıktı, görseller).
  6. Deneysel tasarım (senaryolar, seed'ler, split stratejisi).
  7. **Sonuçlar:**
     - Baseline tablo (model × senaryo, mean ± std, hem SKAB hem BATADAL).
     - SKAB fold-bazlı sonuçlar.
     - BATADAL temporal test seti sonuçları.
     - Gürültü etkisi karşılaştırması.
     - Unseen senaryo davranışı.
     - Parametre sweep heatmap'leri.
     - Wilcoxon/McNemar p-değerleri tablosu.
  8. Açıklanabilirlik örnekleri (3–5 karar trace + state diagram + transition heatmap).
  9. Tartışma: derin öğrenme vs otomata trade-off'u (performance / interpretability / noise robustness).
  10. **Tasarım Kararları ve Gerekçeleri** (`DECISIONS.md`'den özet): PDF'de yoruma açık bırakılan 9 nokta + bizim seçimimiz + neden. Sunumda bu maddeler savunulacak.
  11. Sınırlılıklar ve gelecek çalışma.
  12. Kurulum + çalıştırma talimatı.
- [ ] **README'yi ilgi çekici kıl:** [awesome-github-profile-readme](https://github.com/abhisheknaiidu/awesome-github-profile-readme) deposundan ilham alarak **bağlamla ilişkili ve faydalı** görsel öğeler ekle — rozetler (shields.io: Python/PyTorch/lisans/durum), teknoloji ikonları (skillicons.dev), ortalanmış başlık/banner, gerekirse animasyonlu/typing başlık, Mermaid pipeline diyagramı. Süs için süs değil; her öğe projeyi anlatmaya hizmet etmeli. (Profil-özel öğelerden — kişisel GitHub stats kartları gibi — kaçın, bunlar proje README'sine uymaz.)
- [ ] Tüm görseller `results/figures/` altında, README'den linklenmiş.
- [ ] Commit dağılımı kontrol: Kerem ≈ Efe (~50/50).
- [ ] Tüm `test-logs/faz-N.txt` repoda mevcut.
- [ ] `docker-compose` benzeri yok — Python ortamı için `environment.yml` + README'de kurulum kontrol.
- [ ] Son sanity run: temiz clone → `conda env create` → `pytest` → tüm green → bir baseline run.
- [ ] **AGENTS.md'yi güncelle (proje tamamlandı).**
- [ ] **Final akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı [docs/faz-yedekleri.md](docs/faz-yedekleri.md)'ye yaz.
- [ ] **(Repo public yapılacaksa — en son, her şey bittiğinde, ayrı bir SİLME commit'i olarak)** Türkçe planları + PDF'leri (`AGENTS.md`, `docs/`, varsa `DECISIONS.md`) `git rm` ile sil ve commit'le. **Kullanıcı onayı zorunlu.**
  - Not: Bu, dosyaları yalnızca **güncel durumdan** kaldırır; eski commit'lerde görünmeye devam ederler. Repo private kaldığı sürece sorun değil. (Geçmişten tamamen silmek istenmiyor — riskli bulundu.)


---

## Yorum Kararları (PDF'de açık olmayan, bizim tasarım seçimimiz)

PDF'nin açıkça çözmediği 9 noktada akademik yorumumuz + sunum savunması ayrı dosyada: **[docs/yorum-kararlari.md](docs/yorum-kararlari.md)**. Kapsadığı noktalar: veri seti seçimi, BATADAL etiket sütunu, otomata granülaritesi, anomaly threshold, unseen senaryosu, BATADAL split fallback, GRU dahil mi, noise σ seviyesi, PCA bileşen sayısı.

> Bu kararlar sunumda savunulacak ve README'de belirtilecek. Bir karar değişir/eklenirse **önce [docs/yorum-kararlari.md](docs/yorum-kararlari.md)'yi güncelle**, `DECISIONS.md`'ye işle.

---
