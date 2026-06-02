# Faz Yedekleri (Arşiv)

> **Bu dosya nedir?** AGENTS.md'deki faz adımları, commit sonrası kısaltılıp özetle değiştirilir (context kısa kalsın diye). Buraya ise **hiçbir şey silinmeden** her fazın orijinal hali ve yapılan işin basit anlatımı **eklenerek** birikir. Yani AGENTS.md "güncel ve kısa" kalır, bu dosya "tam geçmiş" olur.
>
> **Akış (her faz için):**
> 1. **Faza başlamadan önce:** O fazın AGENTS.md'deki tüm maddeleri (A + B, checkbox'lar dahil) buraya olduğu gibi kopyalanır (`## FAZ N — Başlangıç Yedeği` başlığı altında).
> 2. **Faz bitip commit atıldıktan sonra:** Yapılan işin **basit, herkesin anlayacağı bir dille** (bir çocuğa anlatır gibi; teknik terim varsa önce kısaca açıklanarak) özeti buraya eklenir (`### FAZ N — Ne Yaptık (sade anlatım)` başlığı altında), commit/versiyon notuyla birlikte.
>
> Bu dosyaya **ekleme yapılır, silme yapılmaz.** Yeni faz hep en alta eklenir.

---

<!-- Faz yedekleri buraya eklenecek. İlk faz başladığında bu satırın altına yazılır. -->

## FAZ 0 — Başlangıç Yedeği

**Sorumlu: Kerem**

### A — Testler (önce commit'le)
- [ ] `tests/test_environment.py`: PyTorch import + CUDA available kontrolü (varsa).
- [ ] `tests/test_data_paths.py`: `data/skab/` ve `data/batadal/` klasörlerinin varlığını ve beklenen dosya sayısını doğrula (fail-fast).
- [ ] **Testleri commit'le.**

### B — Uygulama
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
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı bu dosyaya yaz.
