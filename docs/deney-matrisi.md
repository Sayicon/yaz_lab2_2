# Deney Matrisi (Boyut Kontrolü)

> **⚠️ SENKRON KURALI:** Bu dosya `AGENTS.md`'den ayrılmıştır. Deney matrisi (model sayısı, seed listesi, senaryolar, param grid, run sayısı) değişirse **önce bu dosyayı aç ve güncelle**; AGENTS.md yalnızca buraya işaret eder.

Tam tarama korkutucu görünüyor, ama **iki aşamalı tasarımla** yönetilebilir:

**Aşama 1 — Baseline karşılaştırma (sabit param):**
- window=4, alphabet=3
- 2 veri seti × 4 model (LSTM, 1D-CNN, GRU?, Automata) × 3 senaryo × 5 seed = **120 run**

**Aşama 2 — Otomata parametre sweep:**
- window ∈ {3,4,5,6}, alphabet ∈ {3,4,5,6} → 16 kombinasyon
- 2 veri seti × 1 model (sadece automata) × 1 senaryo (orijinal) × 3 seed = **96 run**
- (Param sweep'te 5 seed yerine 3 seed — varyans yine raporlanır, ama compute %40 düşer)

**Toplam ≈ 216 run.** DL model run'ı T4'te ~2-5 dk → ~10 saat compute. Otomata CPU'da saniyeler. Yönetilebilir.
