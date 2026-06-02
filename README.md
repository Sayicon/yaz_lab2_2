# YazLab II · Proje 2 — Zaman Serisinde Anomali Tespiti

Kocaeli Üniversitesi Bilgisayar Mühendisliği **YazLab II** kapsamında geliştirilen bu proje, zaman serisi verilerinde anomali tespitini iki farklı modelleme yaklaşımıyla karşılaştırır:

- **Derin öğrenme** (LSTM, 1D-CNN) — yüksek doğruluk, sınırlı açıklanabilirlik.
- **Olasılıksal otomata** (PAA + SAX + sliding window) — her kararın gerekçesini üreten, **tam açıklanabilir** sembolik model.

Modeller iki anomali tespit veri seti (**SKAB** ve **BATADAL**) üzerinde, üç senaryoda (orijinal · Gaussian gürültülü · görülmemiş örüntü) değerlendirilir. Çıktı yalnızca performans tablosu değil; her kararın olasılıksal gerekçesini (state geçişleri, path probability, güven skoru) JSON olarak üreten bir açıklanabilirlik modülüdür.

**Teknolojiler:** Python · PyTorch · scikit-learn · pyts · Hydra · pytest

> 🚧 Proje geliştirme aşamasındadır. Ayrıntılı rapor (deney sonuçları, görseller, tartışma) proje sonunda bu dosyaya eklenecektir.
