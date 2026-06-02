# Mimari İlkeleri

> **⚠️ SENKRON KURALI:** Bu dosya `AGENTS.md`'den ayrılmıştır. Mimari bir ilke değişir, eklenir veya kaldırılırsa **önce bu dosyayı aç ve güncelle**; AGENTS.md yalnızca buraya işaret eder. Risk analizi sonrası alınan somut tasarım kararları için ayrı dosyaya bak: `docs/kritik-tasarim-kararlari.md`.

- **Hard-coded yasak.** Tüm sayısal değerler `config/*.yaml`'de. Window size, alphabet size, epoch, batch size, learning rate, seed listesi, PCA bileşen sayısı, Laplace smoothing α, anomaly threshold percentile, noise sigma oranları — hepsi config'ten okunur.
- **Pipeline modülerliği.** Her aşama (loader → preprocessor → model → evaluator → explainer) bağımsız import edilebilir; CLI'dan tek tek çağrılabilir.
- **Data leakage önleme.** `StandardScaler` ve `PCA` yalnızca train fold'da `fit()`, validation/test'te `transform()`. SAX breakpoint'leri (`strategy=normal` ile gauss quantile), SAX sözlüğü ve transition matrix yalnızca train pattern'ları üzerinden. Bu kural `tests/test_data_leakage.py` ile mekanik olarak kontrol edilir (mock fit ile argüman assert).
- **Reproducibility.** Seed listesi `[42, 123, 2026, 7, 999]` config'te sabit. Her run'da `torch.manual_seed`, `np.random.seed`, `random.seed`, `os.environ["PYTHONHASHSEED"]`, `torch.backends.cudnn.deterministic=True`, `torch.backends.cudnn.benchmark=False`.
- **TDD zorunlu** (Levenshtein için PDF'de açıkça yazıyor; biz tüm modüllere yayıyoruz). Her fazda **A: testler önce commit** → **B: uygulama**.
- **OOP + SOLID.** `BaseModel` interface; LSTM/CNN/GRU/Automata bunu implement eder. Açıklanabilirlik modülü model tipinden bağımsız (strategy pattern).
