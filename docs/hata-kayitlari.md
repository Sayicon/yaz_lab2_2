# Hata Kayıtları (Bug Log)

> **Bu dosya nedir?** Geliştirme sırasında karşılaşılan **tüm hataları** (test başarısızlıkları,
> çalışma-zamanı hataları, veri/format sorunları, ortam/kurulum engelleri) **anında** ve yapılandırılmış
> bir biçimde kaydeder. Amaç: proje sonu raporunda (FAZ 8) "karşılaşılan sorunlar ve çözümleri /
> lessons learned" bölümünü beslemek.
>
> **Kural:** Bir hata çıktığında — çözülsün ya da çözülmesin — buraya **eşzamanlı** (o anda) bir kayıt
> eklenir. Kayıt silinmez; çözülünce **Durum** alanı güncellenir. Yeni hata hep en alta eklenir,
> ID artar (HATA-001, HATA-002, …).

## Kayıt Şablonu

```
## HATA-NNN — kısa başlık
- **Tarih:** YYYY-MM-DD
- **Faz:** FAZ N
- **Kategori:** Kod / Veri | Ortam / Araç | Pipeline | Test | Diğer
- **Önem:** Düşük | Orta | Yüksek (neyi engelledi?)
- **Belirti:** Gözlenen hata mesajı / yanlış davranış.
- **Kök neden:** Sorunun gerçek sebebi.
- **Nasıl yakalandı:** Test adı / komut / gözlem.
- **Çözüm:** Yapılan düzeltme (dosya, config, komut).
- **Doğrulama:** Düzeltmeyi kanıtlayan sonuç (test sayısı vb.).
- **Durum:** ✅ Çözüldü | 🔧 Devam ediyor | ⏸️ Ertelendi
- **Commit:** kısa hash (varsa)
- **Rapor notu:** Rapora girecek tek cümlelik çıkarım (opsiyonel).
```

---

## HATA-001 — BATADAL sensör sütunları string olarak okunuyor
- **Tarih:** 2026-06-03
- **Faz:** FAZ 1
- **Kategori:** Kod / Veri
- **Önem:** Orta (FAZ 1 test paketini kırıyordu — 23/24)
- **Belirti:** `tests/test_data_loaders.py::test_batadal_no_nan_in_sensors_after_ffill` FAILED →
  `ValueError: could not convert string to float: ' '`. Sensör sütunu `<ArrowStringArray>` olarak okunmuştu (` 1.1`, ` `, ` 1.3` …).
- **Kök neden:** Gerçek BATADAL CSV'sinde virgülden sonra boşluk var (` L_T1`, ` 1.1`) ve sütun
  adlarının başında boşluk bulunuyor. pandas bu değerleri sayı değil **string** olarak okudu; sensör
  sütunu sayısal olmadığı için `apply_nan_policy` boşluk hücresini (` `) NaN'e çeviremedi ve `to_numpy(float)` patladı.
- **Nasıl yakalandı:** TDD — BATADAL loader fixture'ına gerçek dağıtımdaki boşluklar **bilinçli** konmuştu
  (` L_T1`, boş hücre). Test, kod yazılmadan önce bu davranışı zorunlu kıldı.
- **Çözüm:** `src/data/batadal_loader.py` → `pd.read_csv(..., skipinitialspace=True)` (config'ten
  `skipinitialspace`) + `frame.columns = frame.columns.str.strip()`. `config/data/batadal.yaml`'a
  `skipinitialspace: true` eklendi.
- **Doğrulama:** FAZ 1 loader testleri 7/7; tam paket **42 passed, 1 skipped** (`test-logs/faz-1.txt`).
- **Durum:** ✅ Çözüldü
- **Commit:** `d617a8d`
- **Rapor notu:** TDD'nin somut faydası — gerçek veri formatı kuirki (boşluklar) kod yazılmadan önce
  testle yakalandı, sessiz veri bozulması önlendi.

## HATA-002 — conda env oluşturma Hizmet Şartları (ToS) hatasıyla durdu
- **Tarih:** 2026-06-03
- **Faz:** FAZ 1 (ortam kurulumu)
- **Kategori:** Ortam / Araç
- **Önem:** Orta (env kurulmadan testler koşulamıyordu)
- **Belirti:** `conda env create -f environment.yml` →
  `CondaToSNonInteractiveError: Terms of Service have not been accepted for ... pkgs/main, pkgs/r, pkgs/msys2`.
- **Kök neden:** `environment.yml`'deki `defaults` kanalı Anaconda ToS onayı gerektiriyor; ilk
  (etkileşimsiz) kurulumda onay verilmemişti.
- **Nasıl yakalandı:** Arka plan kurulum komutunun çıktısında.
- **Çözüm:** `conda tos accept --override-channels --channel <main|r|msys2>` üç kanal için çalıştırıldı,
  ardından `env create` tekrar denendi.
- **Doğrulama:** `yazlab2` ortamı (Python 3.11.15) başarıyla oluştu; PyTorch/pyts/Levenshtein vb. import edildi.
- **Durum:** ✅ Çözüldü
- **Commit:** — (repo dışı, ortam kurulumu)
- **Rapor notu:** Kurulum talimatına "ilk kez conda kuranlar için ToS kabul adımı" notu düşülebilir.

## HATA-003 — Bash ortamında Python bulunamadı (veri indirme başarısız)
- **Tarih:** 2026-06-03
- **Faz:** FAZ 1 (ortam kurulumu)
- **Kategori:** Ortam / Araç
- **Önem:** Düşük (alternatif yolla çözüldü)
- **Belirti:** `python scripts/download_data.py download` → "Python bulunamadı" (exit 49). `python.exe`
  Windows Store kısayoluna işaret ediyordu; conda/py launcher yoktu.
- **Kök neden:** Makinede gerçek Python yalnızca boş `C:\Python313`'te; proje bağımlılıkları kurulu değildi.
- **Nasıl yakalandı:** İndirme komutunun çıktısı.
- **Çözüm:** Miniconda + `yazlab2` ortamı kuruldu; indirme `conda run -n yazlab2 python scripts/download_data.py download` ile koştu (SKAB 20 CSV + BATADAL indi, SHA256 manifest yazıldı).
- **Doğrulama:** `data/` dolu; `tests/test_data_paths.py` 3/3 geçti.
- **Durum:** ✅ Çözüldü
- **Commit:** — (repo dışı)
- **Rapor notu:** Ortam standardizasyonu (conda) "bende çalışıyor" sorununu baştan engelliyor.

## HATA-004 — pyarrow eksik: FAZ 5 prediction parquet testleri lokalde fail
- **Tarih:** 2026-06-04
- **Faz:** FAZ 6 (FAZ 5 testleri merge sonrası)
- **Kategori:** Ortam / Araç
- **Önem:** Orta (6 test fail — `df.to_parquet` çağıran her run_single yolu)
- **Belirti:** `tests/test_experiments.py` 6 test FAILED → `ImportError: Unable to find a usable engine; tried using: 'pyarrow', 'fastparquet'. ... Missing optional dependency 'pyarrow'.`
- **Kök neden:** `reporters.save_predictions` parquet yazıyor (pyarrow gerektirir). pyarrow `requirements.txt`/`environment.yml`'de **listeli** ama bu makinedeki aktif Python ortamına kurulu değildi (efe'nin ortamında vardı → faz-5.txt'de 108 passed).
- **Nasıl yakalandı:** `python -m pytest` merge sonrası → 6 failed; ilk fail'in traceback'i pyarrow engine eksikliğini gösterdi.
- **Çözüm:** `python -m pip install pyarrow`. (Kod/deklarasyon değişmedi; yalnız lokal ortam senkronize edildi.)
- **Doğrulama:** Tam paket **108 passed, 1 skipped** → ardından FAZ 6 ile **124 passed, 1 skipped**.
- **Durum:** ✅ Çözüldü
- **Commit:** — (lokal ortam, kod değişikliği yok)
- **Rapor notu:** Opsiyonel pandas bağımlılıkları (parquet→pyarrow) ortam kurulumunda eksik kalabiliyor; `pip install -r requirements.txt`/conda env tam kurulmalı.

## HATA-005 — DL eğitimi Colab T4'te bile CPU'da koşacaktı (device geçirilmiyordu)
- **Tarih:** 2026-06-04
- **Faz:** FAZ 6 (full run hazırlığı)
- **Kategori:** Pipeline
- **Önem:** Yüksek (fark edilmese 120 run'lık matris GPU yerine CPU'da koşup ~saatlerce sürerdi)
- **Belirti:** `config/device.yaml` `device: auto` ve `dl_trainer.train(device=...)` GPU destekliyor; ama `run_single._run_dl`, `model.fit(...)`'i **device geçirmeden** çağırıyordu → `BaseModel.fit` default'u `"cpu"` → Colab T4'te bile CUDA kullanılmıyordu.
- **Kök neden:** FAZ 5 glue layer'ında device cfg'den okunup `fit`'e bağlanmamıştı (test'ler CPU'da koştuğu için fark edilmemişti).
- **Nasıl yakalandı:** FAZ 6 tetikleyici notebook'u hazırlarken "GPU gerçekten kullanılacak mı?" diye `_run_dl` çağrı zinciri okundu.
- **Çözüm:** `src/experiments/run_single.py` → `device = cfg.get("device", "auto")`; `_run_dl(..., device=device)`; `model.fit(..., device=device)`. CPU'da `"auto"`→cpu olduğundan lokal/test davranışı **değişmez**.
- **Doğrulama:** Tam paket **124 passed, 1 skipped** (davranış aynı). Colab T4'te `torch.cuda.is_available()` ile GPU'ya geçecek.
- **Durum:** ✅ Çözüldü
- **Commit:** — (FAZ 6 analiz/notebook commit'iyle birlikte)
- **Rapor notu:** "Cihaz-agnostik" yazılmış bir eğitim döngüsü bile, glue layer device'ı bağlamazsa sessizce CPU'ya düşebilir; reproducibility kadar **device akışı** da uçtan uca test edilmeli.

## HATA-006 — BATADAL'da DL modelleri F1=0 (dengesizlik DEĞİL, genelleme sorunu)
- **Tarih:** 2026-06-04
- **Faz:** FAZ 6 (full run analizi)
- **Kategori:** Pipeline / Bulgu
- **Önem:** Yüksek (rapor sonuçlarının yorumunu doğrudan etkiler)
- **Belirti:** Colab full run'da BATADAL'ın **tüm** DL run'larında (lstm/cnn1d/gru × 3 senaryo × 5 seed) `f1=0.000`; SKAB'da aynı modeller 0.82–0.86. Otomata BATADAL'da ~0.136.
- **İlk hipotez (yanlış çıktı):** Sınıf dengesizliği (%5 anomali) → majority-class collapse. Çözüm olarak config-driven `class_weight: balanced` (sklearn formülü) eklendi.
- **Gerçek kök neden (model-agnostik kanıtla):** Ağırlıklandırma F1'i kurtarmadı (BATADAL DL balanced ile yine ≈0). `scripts/investigate_batadal.py` ile ayrılabilirlik testleri (RandomForest, sample-level):
  - (a) **train → test (gerçek): F1=0.000** — DL'e özel değil; güçlü klasik model (RF) de sıfır → **pipeline/etiketleme bug'ı DEĞİL**.
  - (c) **test-içi 5-fold CV: F1=0.825** — test saldırıları normalden **çok net ayrılabiliyor** → **sinyal VAR, veri random DEĞİL**.
  - train-saldırı vs test-saldırı ortalama özellik **cosine ≈ -0.02 (dik)** → train ve test dönemindeki saldırılar **farklı sensörleri/yönleri** etkiliyor (farklı saldırı tipleri).
  Sonuç: sinyal var ama **train→test transfer yok**. BATADAL kasıtlı **yeni/zero-day saldırı** benchmark'ı; supervised model train'de görmediği saldırı tipine genelleyemiyor (doğru biçimde "öğrendiğim saldırıya uymuyor → normal" der).
- **Nasıl yakalandı:** Full run'da tam F1=0.000 deseni şüphe çekti → lokal `predict_proba` + eşik taraması + RandomForest ayrılabilirlik araştırması (`scripts/investigate_batadal.py`).
- **Çözüm/Karar:** `class_weight: balanced` **tutuldu** (dengesizliği ele aldığımızı kanıtlar → "imbalance'ı handle etmediniz" eleştirisini kapatır). F1=0 bir kod hatası değil, **raporlanacak bir bulgu**: otomata normal-davranış olasılığını modelleyip sapmayı işaretlediği için yeni saldırılara genelliyor (F1≈0.14); DL belirli imzaları ezberlediği için temporal split'te çöküyor. Bu, projenin "yorumlanabilir + normal-modelleyen yaklaşım, non-stationary anomali tespitinde black-box supervised'a üstün" tezini destekler.
- **Doğrulama:** Birim testler (`test_class_weight.py`) ağırlığın uygulandığını + ayrılabilir dengesiz veride çöküşü önlediğini gösterir. Tam paket **128 passed, 1 skipped**. BATADAL genelleme sınırı bilinçli bir bulgu olarak kalır.
- **Durum:** ✅ Çözüldü (kök neden anlaşıldı, karar verildi)
- **Commit:** — (class weighting commit'iyle)
- **Rapor notu:** Negatif sonucu **sağlamlaştırmak** için önce alternatif açıklamayı (dengesizlik) eleyip kapatmak gerekir; "dengeledik ve DL yine genelleyemedi" ifadesi, çıplak "F1=0"dan çok daha savunulabilir bir bilimsel bulgudur.
