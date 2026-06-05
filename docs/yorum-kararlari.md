# Yorum Kararları (PDF'de açık olmayan, bizim tasarım seçimimiz)

> **⚠️ SENKRON KURALI:** Bu dosya `AGENTS.md`'den ayrılmıştır. Bir yorum kararı değişir veya yeni bir karar eklenirse **önce bu dosyayı aç ve güncelle**, ayrıca `docs/DECISIONS.md`'ye işle; AGENTS.md yalnızca buraya işaret eder.

> **Not:** Hocaya soru sorma kanalı yok. Bu kararlar PDF'nin açıkça çözmediği noktalarda **bizim akademik yorumumuzdur**. Her birinin gerekçesi sunumda savunulabilir olmalı; README'de açıkça belirtilir.

| # | Karar Noktası | Bizim Seçimimiz | Savunma |
|---|---|---|---|
| 1 | Veri seti | SKAB + BATADAL | Ana PDF Bölüm III ve rubrik birebir bunu söylüyor. EK doküman içi boş şablon ("xx. Grup"). |
| 2 | BATADAL etiket sütunu | `ATT_FLAG` | BATADAL Training Dataset 2'nin resmi etiket adı. Faz 1 loader'ı fail-fast doğrular. README'de belirtilir (PDF zaten ister). |
| 3 | Otomata karar granülaritesi | Window-level → sample-level broadcast | PDF örneği (Bölüm X.E) zaten time_step başına tek karar üretiyor. DL ile aynı uzunlukta çıktı + McNemar uyumluluğu. |
| 4 | Anomaly threshold | Train path-prob dağılımının 5. percentile'ı | PDF "düşük olasılık → anomali" diyor, eşik vermiyor. Sabit (0.05) yanlış: window/alphabet değişince skala değişir. Percentile data-driven + parametre-bağımsız. Config'te değiştirilebilir. |
| 5 | Unseen senaryosu | **Doğal unseen** (PDF Bölüm VI.A birebir) | PDF: "Test sırasında sözlükte bulunmayan pattern'lar unseen kabul edilir." Doğal olarak test'te gerçekleşir. Sentetik unseen **opsiyonel ek analiz** olarak rapora eklenir (rubrik 5 "analitik derinlik" için bonus). |
| 6 | BATADAL split anomalisi (fallback) | Supervised default; eğer Faz 0 EDA train split'inde anomali bulamazsa unsupervised | Pratikte BATADAL TD2'de saldırılar zaman boyunca yayılmış, sorun beklenmiyor. Plan'da fallback olarak hazır. |
| 7 | GRU dahil mi? | LSTM + 1D-CNN default; GRU zaman kalırsa | PDF "en az iki" → minimum karşılanıyor. GRU ek puan vermiyor ama analitik derinlik artırıyor. |
| 8 | Noise σ seviyesi | σ_ratio=0.10 default + {0.05, 0.20} ek seviye | PDF sadece "Gaussian noise" diyor. Üç seviye gürültü duyarlılık eğrisi üretir → rubrik 5 "analitik derinlik". |
| 9 | PCA bileşen sayısı | Otomata için PC1 (zorunlu); DL'ler için **ham normalize sensörler** (PCA YOK) | PDF Bölüm IV PCA'yı **otomata için zorunlu** kılıyor; DL için "çok değişkenli durumda" diyor — yoruma açık. DL'i çok değişkenli besleyerek model paradigmaları arasındaki fark (DL'in çok boyutlu öğrenme avantajı vs otomata'nın 1D kısıtı) açıkça gösterilir. Bu **bilinçli tasarım**, README'de tartışılır. |
