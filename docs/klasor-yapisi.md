# Klasör Yapısı

> **⚠️ SENKRON KURALI:** Bu dosya `AGENTS.md`'den ayrılmıştır. Klasör yapısında bir değişiklik olursa (yeni modül, yeni test, yeni dizin, taşıma vb.) **önce bu dosyayı aç ve güncelle**. "Evdeki hesap çarşıya uymadıysa" — yani plandaki yapı uygulamada değiştiyse veya yeni bir dosyaya ihtiyaç duyulduysa, ajanın ilk işi bu plan dosyasını açıp gerekli değişikliği yapmaktır. AGENTS.md yalnızca bu dosyaya işaret eder.

## Şu An Fiziksel Olarak Mevcut Olanlar

Aşağıdaki büyük ağaç **hedef (planlanan)** yapıdır; çoğu dosya fazlar ilerledikçe oluşturulacaktır. **FAZ 0 sonunda** repoda gerçekten var olanlar:

```
yaz_lab2_proje2/
├── AGENTS.md                          # tek source of truth
├── README.md
├── LICENSE
├── docs/DECISIONS.md                       # tasarım kararları (sunum savunması)
├── .gitignore
├── environment.yml                    # conda env
├── requirements.txt                   # pip fallback (Colab)
├── pyproject.toml                     # pytest yapılandırması (pythonpath=.)
├── config/                            # Hydra config'leri (FAZ 0 iskeleti)
│   ├── config.yaml
│   ├── device.yaml
│   ├── data/{skab,batadal}.yaml
│   ├── model/{automata,lstm,cnn1d,gru}.yaml
│   └── experiment/{baseline,noise,unseen,param_sweep}.yaml
├── src/                               # paket iskeleti (__init__.py'ler; modüller FAZ 1+'da)
│   └── {data,models,automata,explainability,evaluation,experiments}/__init__.py
├── tests/                             # FAZ 0: test_environment.py, test_data_paths.py
├── scripts/
│   ├── download_data.py               # SKAB+BATADAL indir + SHA256 hash kontrol
│   └── hydra_sanity.py                # minimal @hydra.main compose+override doğrulaması
├── notebooks/
│   └── 01_data_exploration.ipynb      # EDA — KARAR VERİCİ (BATADAL supervised/unsupervised)
├── results/{tables,figures,decisions_samples}/   # .gitkeep ile tutulur
├── test-logs/                         # faz-N.txt pytest çıktıları
├── data/                              # .gitignore'da (download_data.py doldurur)
└── docs/
    ├── klasor-yapisi.md               # bu dosya
    ├── mimari-ilkeleri.md
    ├── kritik-tasarim-kararlari.md
    ├── deney-matrisi.md
    ├── yorum-kararlari.md
    ├── faz-yedekleri.md               # faz arşivi (commit sonrası kısaltılan adımların tam hali burada birikir)
    ├── yazlab2_v3.pdf                 # HOCANIN ANA SUBJECT'İ (ödev metni) — bu plan bundan analiz edilerek üretildi
    └── yazlab2-EK.pdf                 # HOCANIN EK SUBJECT'İ (rapor örnek şablonu)
```

> **📄 PDF'ler hakkında:** `docs/yazlab2_v3.pdf` ve `docs/yazlab2-EK.pdf`, hocanın paylaştığı ödev metinleridir (subject). Bu plan zaten bu iki PDF detaylıca analiz edilerek oluşturulmuştur. **Ajan, gerçekten kafasına takılan ve plan/dokümanlardan yanıt bulamadığı bir şey olmadıkça bu PDF'leri açıp okumaz** (token israfı + halüsinasyon riski). Açması gerekirse `yazlab2_v3.pdf` ana otoritedir.

## Hedef (Planlanan) Tam Yapı

```
yaz_lab2_proje2/
├── AGENTS.md                          # tek source of truth (özet + yönlendirme)
├── LICENSE
├── docs/                              # AGENTS.md'den ayrılan detay planlar
│   ├── klasor-yapisi.md               # bu dosya
│   ├── mimari-ilkeleri.md
│   ├── kritik-tasarim-kararlari.md
│   ├── deney-matrisi.md
│   ├── yorum-kararlari.md
│   ├── faz-yedekleri.md               # faz arşivi (silinmez, eklenir)
│   ├── hata-kayitlari.md              # bug log — çıkan her hata eşzamanlı kaydedilir (rapor için)
│   ├── yazlab2_v3.pdf                 # hocanın ana subject'i (gerekmedikçe açılmaz)
│   └── yazlab2-EK.pdf                 # hocanın ek subject'i (gerekmedikçe açılmaz)
├── README.md                          # rapor (faz sonunda doldurulur)
├── environment.yml                    # conda env
├── requirements.txt                   # pip fallback (Colab için)
├── .gitignore
│
├── config/                            # Hydra config'leri (TÜM PARAMETRELER BURADA)
│   ├── config.yaml                    # ana entry
│   ├── data/
│   │   ├── skab.yaml
│   │   └── batadal.yaml
│   ├── model/
│   │   ├── lstm.yaml
│   │   ├── cnn1d.yaml
│   │   ├── gru.yaml                   # opsiyonel
│   │   └── automata.yaml
│   ├── experiment/
│   │   ├── baseline.yaml              # window=4, alphabet=3
│   │   ├── param_sweep.yaml           # window∈{3,4,5,6}, alphabet∈{3,4,5,6}
│   │   ├── noise.yaml
│   │   └── unseen.yaml
│   └── device.yaml
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── dataset.py                 # LoadedDataset konteyneri (frame + feature_columns + label)
│   │   ├── skab_loader.py             # valve1+valve2 concat, source_file metadata
│   │   ├── batadal_loader.py          # Training Dataset 2, zaman sıralı split
│   │   ├── preprocessing.py           # normalize (train-fit), PCA (train-fit), apply_nan_policy
│   │   ├── noise.py                   # Gaussian noise injection (normalize sonrası)
│   │   ├── unseen_synthesizer.py      # YENİ: sentetik unseen pattern üretimi
│   │   └── splits.py                  # GroupKFold (SKAB), temporal split (BATADAL), windowed_view
│   │
│   ├── models/
│   │   ├── base.py                    # ortak interface (fit/predict/predict_proba)
│   │   ├── lstm.py
│   │   ├── cnn1d.py
│   │   ├── gru.py
│   │   ├── autoencoder.py             # YENİ: BATADAL unsupervised fallback (placeholder)
│   │   └── dl_trainer.py              # ortak training loop (epoch, early stop, seed, NaN guard, checkpoint)
│   │
│   ├── automata/
│   │   ├── paa.py                     # Piecewise Aggregate Approximation
│   │   ├── sax.py                     # Symbolic Aggregate approXimation
│   │   ├── pattern_extractor.py       # sliding window → pattern stream
│   │   ├── transition_matrix.py       # state → state geçiş olasılıkları + Laplace smoothing
│   │   ├── unseen_handler.py          # Levenshtein-based nearest pattern mapping
│   │   └── classifier.py              # path probability tabanlı anomaly decision
│   │
│   ├── explainability/
│   │   ├── decision_trace.py          # JSON formatında karar açıklaması
│   │   ├── confidence.py              # güven skoru hesaplama
│   │   ├── counterfactual.py          # OPSIYONEL: alternatif pattern analizi
│   │   └── visualizer.py              # state diagram, transition heatmap
│   │
│   ├── evaluation/
│   │   ├── metrics.py                 # accuracy, precision, recall, f1
│   │   ├── statistical_tests.py       # Wilcoxon, McNemar
│   │   ├── plots.py                   # confusion / PR / ROC çizimleri
│   │   └── reporters.py               # CSV/JSON output, tablo formatı
│   │
│   └── experiments/
│       ├── run_single.py              # tek deney (1 model, 1 seed, 1 senaryo)
│       ├── run_matrix.py              # tüm matris (Hydra multirun)
│       ├── baseline.py                # Aşama 1 baseline analiz sürücüsü (tablolar + testler)
│       └── param_sweep.py             # Aşama 2 otomata window×alphabet sweep + heatmap
│
├── tests/                             # pytest — ÖNCE YAZILIR (TDD)
│   ├── test_environment.py
│   ├── test_data_paths.py
│   ├── test_data_loaders.py
│   ├── test_preprocessing.py
│   ├── test_splits.py
│   ├── test_window_boundary.py        # YENİ: pencere source_file aşmaz
│   ├── test_noise.py
│   ├── test_paa_sax.py
│   ├── test_transition_matrix.py
│   ├── test_unseen_handler.py         # Levenshtein PDF'de ZORUNLU
│   ├── test_classifier.py             # YENİ: log-space path prob, threshold
│   ├── test_explainability.py         # JSON şema doğrulama
│   ├── test_confidence.py
│   ├── test_dl_models.py
│   ├── test_experiments.py
│   ├── test_metrics.py
│   ├── test_statistical_tests.py
│   ├── test_unseen_synthesizer.py     # YENİ: sentetik unseen üretimi
│   ├── test_full_pipeline.py
│   ├── test_param_sweep.py
│   └── test_data_leakage.py           # train-fit only kontrolü (mock-based)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb      # EDA — sadece keşif, pipeline'a etki etmez
│   ├── 02_automata_walkthrough.ipynb  # otomata adımlarını görsel açıklama
│   └── run_experiments.ipynb          # Colab tetikleyici
│
├── outputs/                           # Hydra otomatik yazar — .gitignore'da
│   └── <timestamp>/
│       ├── .hydra/config.yaml
│       ├── metrics.json
│       ├── decisions.jsonl            # her karar için açıklama
│       └── figures/
│
├── results/                           # final raporlanacak sonuçlar (commit'lenir)
│   ├── tables/                        # CSV
│   ├── figures/                       # PNG/SVG
│   ├── decisions_samples/             # JSON örnekleri
│   └── prediction_timeline/           # dashboard için per-step tahmin JSON'ları
│
├── dashboard/                         # statik tek-sayfa rapor paneli (AnomalyLens)
│   └── index.html                     # file:// ile açılır; veri scripts/build_dashboard_data.py ile gömülür
│
├── data/                              # ham veri — .gitignore'da, README'de indirme linki
│   ├── skab/
│   └── batadal/
│
└── test-logs/                         # her faz sonunda pytest çıktısı (eski projedeki gibi)
    ├── faz-1.txt
    └── ...
```
