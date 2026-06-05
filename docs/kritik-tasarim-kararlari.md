# Kritik Tasarım Kararları (Risk Analizi Sonrası)

> **⚠️ SENKRON KURALI:** Bu dosya `AGENTS.md`'den ayrılmıştır. Buradaki bir karar değişir veya yeni bir karar eklenirse **önce bu dosyayı aç ve güncelle**, gerekçesini `docs/DECISIONS.md`'ye de yaz; AGENTS.md yalnızca buraya işaret eder.

Bu kararlar PDF'de **açıkça yazmıyor** ama uygulama tutarlılığı için zorunlu. `docs/DECISIONS.md`'de gerekçeleriyle saklanır.

- **Otomata karar granülaritesi: window-level → sample-level broadcast.** Otomata window başına karar üretir, sonra window içindeki tüm sample'lara aynı etiket yayılır. Bu sayede DL (sample-level çıktı) ile **apples-to-apples** karşılaştırma + McNemar testi mümkün olur.
- **Anomaly threshold: train path probability dağılımının 5. percentile'ı** (default; config'te değiştirilebilir). Sabit sayı (0.05 gibi) yanlış çünkü window/alphabet değişince olasılık skalası değişir.
- **Path probability log-space hesaplanır.** Underflow önlenir. Raporda hem `log_prob` hem `exp(log_prob)` sunulur, kısa diziler için PDF örnek formatı (0.108) korunur.
- **Laplace smoothing zorunlu:** `P(s_i → s_j) = (count + α) / (total + α × |observed_states|)`, default `α=1.0`. Sıfır transition probability yok. Sparse dict + lazy smoothing ile bellek korunur (state explosion için).
- **Sliding window `source_file` sınırını aşmaz.** SKAB'da farklı CSV'lerin birleşim noktasında window üretilmez (yapay pattern olur). Test edilecek.
- **SKAB için `StratifiedGroupKFold` (mümkünse, yoksa `GroupKFold`).** Anomaly oranı fold'lar arası dengelenir. F1 hesabında `zero_division=0`.
- **Unseen senaryosu iki yorum birlikte raporlanır:** (a) doğal unseen rate (test setinde sözlük dışı pattern oranı, ekstra üretim yok), (b) sentetik unseen stress-test (test pattern'larının %X karakteri rastgele permüte edilir, config'te oran).
- **BATADAL supervised/unsupervised seçimi Faz 1 sonunda kesinleşir.** Eğer `ATT_FLAG` zaman dağılımı eğitimde anomali bırakmıyorsa unsupervised'a düşülür (autoencoder reconstruction error). `docs/DECISIONS.md`'ye karar yazılır.
- **Noise injection normalize sonrası uygulanır.** Sigma her sensörün train std'sine oran olarak verilir (`sigma_ratios: [0.05, 0.10, 0.20]`, default 0.10 raporlanır).
- **SAX numerosity reduction kapalı.** Stride=1 sliding window ile time alignment korunur.
- **Levenshtein tie-breaking deterministik:** sözlük sorted list olarak tutulur, eşit mesafede alfabetik ilk eleman seçilir.
- **DL sınıf ağırlıklandırma:** `class_weight: balanced` (config'ten, default açık) — dengesiz veride (BATADAL %5) majority-class collapse'a karşı. Not (FAZ 6 bulgusu, bkz. `docs/DECISIONS.md` / HATA-006): ağırlıklandırma tek başına BATADAL'da F1'i kurtarmıyor; asıl sınır supervised DL'in temporal split'teki **genelleme** zaafı — otomata bu senaryoda daha dayanıklı.
