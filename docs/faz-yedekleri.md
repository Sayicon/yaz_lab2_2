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
- [ ] `docs/DECISIONS.md` oluştur: yukarıdaki "Yorum Kararları" tablosunu buraya kopyala. Bu dosya sunum savunması için her zaman elde olacak; yeni karar gerekirse buraya eklenir.
- [ ] Testleri çalıştır → `test-logs/faz-0.txt` olarak kaydet ve commit'le.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*): kullanıcıya sor → onay sonrası doğal mesajla commit (AI/faz izi yok) → tamamlanan adımları özetle kısalt → `📌 Commit: \`<hash>\` · v<N>` notunu ekle → sade anlatımı bu dosyaya yaz.

### FAZ 0 — Ne Yaptık (sade anlatım)

Projeye temiz bir **iskelet** kurduk: kodun yaşayacağı klasörler (`src/`), ayarların
tutulacağı yer (`config/`), test klasörü, küçük yardımcı script'ler ve sonuç klasörleri.
Birkaç terimi kısaca açıklayalım:

- **Hydra:** Tüm ayarları (pencere boyutu, öğrenme hızı, seed gibi) kodun *içine gömmek*
  yerine ayrı `.yaml` dosyalarında tutmamızı sağlayan bir araç. Böylece bir sayıyı
  değiştirmek için kodu kurcalamıyoruz; komut satırından `model=lstm` deyip
  değiştirebiliyoruz. Bunun çalıştığını küçük bir deneme script'iyle (`hydra_sanity.py`)
  doğruladık.
- **Test (pytest):** Programın "her şey yerli yerinde mi?" diye kendi kendini kontrol
  etmesi. İki test yazdık: biri gerekli kütüphaneler kurulu mu (PyTorch vb.) diye bakıyor,
  diğeri veri dosyaları doğru yere indirilmiş mi diye bakıyor. **18 test geçti**, 1 tanesi
  atlandı (o test ekran kartı/GPU isteyen bir test; bu bilgisayarda GPU sürümü kurulu
  olmadığı için atlandı — sorun değil, ağır işleri zaten Colab'da koşturacağız).
- **Veri:** İki hazır veri setini (SKAB ve BATADAL) internetten indiren bir script yazdık.
  Bu script aynı zamanda dosyaların **bozulmadan** indiğini bir tür parmak izi (SHA256)
  ile kontrol ediyor. SKAB'dan 20 dosya, BATADAL'dan 1 büyük dosya indi.
- **Keşif (EDA):** Veriye ilk bakışı yapan bir defter (notebook) hazırladık ve çalıştırdık.
  Bu sadece "bakıp geçmek" değil, **karar verdiren** bir adım. Öğrendiklerimiz:
  - SKAB'da arızalı/normal oranı dosyalar arası dengeli (~%31–40), eksik/bozuk değer yok →
    veriyi adil bölebiliriz.
  - BATADAL'ın eğitim verisinde gerçekten **saldırı örnekleri var** (219 satır) → modeli
    "etiketli" öğretebiliriz.
  - Ama BATADAL'da tek bir "özet sinyal" (PC1) bilginin sadece **%20'sini** taşıyor.
    Otomata modeli tek sinyalle çalıştığı için bu bir **kısıt**; bunu README'ye dürüstçe
    not düştük.

Tüm bunları **iki commit** halinde kaydettik (önce iskelet+ayarlar+testler, sonra
veri indirme+keşif). Ayrıca küçük bir hata yakalayıp düzelttik: ayar dosyalarının olduğu
`config/data/` klasörü, ham verinin `data/` klasörüyle karıştığı için yanlışlıkla
"görmezden gelinenler" listesine düşüyordu; kuralı sadece ana `data/` klasörünü
kapsayacak şekilde sıkılaştırdık.

📌 Commit: `3c5ace1` · v1 — `22c2cb9` · v2

---

## FAZ 1 — Başlangıç Yedeği

**Sorumlu: Efe**

### A — Testler (önce commit'le)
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

### B — Uygulama
- [ ] `src/data/skab_loader.py`: valve1 + valve2 klasörlerini concat, `source_group`/`source_file` ekle, sensör sütunlarını ayır, NaN sanity check.
- [ ] `src/data/batadal_loader.py`: Training Dataset 2 oku, etiket sütununu tespit et (büyük olasılıkla `ATT_FLAG`, README'ye not düş), zaman sıralı, NaN ffill.
- [ ] **BATADAL supervised/unsupervised kararı:** Faz 0 EDA çıktısına bak. Eğer eğitim split'inde anomali kalmıyorsa → unsupervised branch'i hazırla (autoencoder-tabanlı, ayrı `src/models/autoencoder.py` placeholder + `docs/DECISIONS.md`'ye karar olarak yazılır). Kalıyorsa supervised devam.
- [ ] `src/data/preprocessing.py`: `Normalizer` ve `PCAReducer` sınıfları — `fit(train)`, `transform(X)` interface'i.
- [ ] `src/data/splits.py`: `skab_stratified_groupkfold(n_splits=5)` (fallback `GroupKFold`), `batadal_temporal_split(0.6, 0.2, 0.2)`, `windowed_view(X, source_file, window_size)` — dosya sınırını saygılı.
- [ ] `src/data/noise.py`: `add_gaussian_noise(X, sigma_ratio, train_std)` — config'ten sigma_ratio.
- [ ] Testleri çalıştır → `test-logs/faz-1.txt`.
- [ ] **AGENTS.md'yi güncelle (BATADAL supervised/unsupervised kararı dahil).**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*).

### FAZ 1 — Ne Yaptık (sade anlatım)

Bu fazda projenin "veriyi okuyup düzene sokan" katmanını yazdık: ham CSV dosyalarını
alıp modellerin anlayacağı temiz tablolara çeviren kısım. Birkaç terim:

- **Loader (yükleyici):** Diskteki CSV'leri okuyup tek tabloya toplayan kod. SKAB için
  iki klasördeki (valve1, valve2) dosyaları birleştirdik ve her satıra "bu hangi
  dosyadan geldi?" bilgisini (`source_file`) ekledik. Bu önemli: ileride pencere
  kaydırırken iki ayrı dosyayı yanlışlıkla birbirine yapıştırmayalım diye.
- **Normalize:** Farklı ölçekteki sensörleri (biri 0–1, biri 0–1000) ortak ölçeğe
  çekmek. Kritik kural: bu ayarı **sadece eğitim verisinden** öğreniriz, test verisine
  aynısını uygularız — yoksa "kopya çekmiş" (data leakage) oluruz. Bunu mekanik bir
  testle (mock) garanti altına aldık.
- **PCA:** Çok sayıda sensörü tek bir "özet sinyale" indirgeme; otomata tek sinyalle
  çalıştığı için gerekli.
- **Split (bölme):** Veriyi eğitim/doğrulama/test'e ayırma. SKAB'da aynı dosya iki
  parçaya düşmesin diye grup-bazlı; BATADAL'da zaman sırası bozulmasın diye zaman-sıralı
  (ilk %60 eğitim, sonra %20 + %20).
- **Gürültü (noise):** Sinyale kontrollü rastgelelik ekleyip modelin dayanıklılığını
  ölçmek için. Aynı tohumla (seed) hep aynı gürültü çıksın diye tekrarlanabilir yaptık.

Önce testleri yazıp commit ettik (TDD: önce "ne istediğimiz", sonra "nasıl"ı). Sonra
kodu yazdık. Testlerden biri gerçek bir hatayı yakaladı: BATADAL dosyasında virgüllerden
sonra boşluk olduğu için sayılar yanlış okunuyordu; düzelttik.

Önemli karar: BATADAL'ı "etiketli" (supervised) öğretebilir miyiz? Gerçek veriyle
kontrol ettik — eğitim parçasında 102 saldırı örneği var, yani evet. Böylece yedek
plandaki "etiketsiz" yola (autoencoder) hiç gerek kalmadı.

Sonuç: **42 test geçti, 1 tanesi (GPU testi) atlandı.** İki commit: testler + kod.

📌 Commit: `7b877ca` · v3 — `d617a8d` · v4

---

## FAZ 2 — Başlangıç Yedeği

**Sorumlu: Kerem**

### A — Testler (önce commit'le)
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

### B — Uygulama
- [ ] `src/automata/paa.py`: pyts.approximation.PiecewiseAggregateApproximation wrapper.
- [ ] `src/automata/sax.py`: pyts.approximation.SymbolicAggregateApproximation wrapper (`strategy=normal`). Sözlüğü (train'de görülen unique pattern set'i) sorted list olarak sakla. Breakpoint'ler train-fit.
- [ ] `src/automata/pattern_extractor.py`: SAX string'inden window'lu pattern stream; `source_file` boundary saygılı (pencere dosya sınırını aşamaz). Numerosity reduction config'ten (default False).
- [ ] `src/automata/transition_matrix.py`: `fit(pattern_stream)` → **sparse dict** `{from_state: {to_state: count}}` + Laplace α config'ten. `transition_prob(from, to)` lazy probability döndürür (smoothing dahil). `log_transition_prob(from, to)` log-space.
- [ ] `src/automata/unseen_handler.py`: `map_to_nearest(unknown_pattern, sorted_known_list)` — Levenshtein, deterministik tie-break.
- [ ] `src/automata/classifier.py`: `predict(sequence)` window-level kararlar → sample-level broadcast. Path probability log-space. Threshold train percentile'ından gelir.
- [ ] Testleri çalıştır → `test-logs/faz-2.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*).

### FAZ 2 — Ne Yaptık (sade anlatım)

Bu fazda projenin "açıklanabilir" modelinin beynini yazdık: sayısal sinyali harflere
çeviren ve "bu harf dizisi normal mi, tuhaf mı?" diye karar veren bir **olasılıksal
otomata**. Otomata, bir tür "durum makinesi": sinyali küçük desenlere (pattern) böler,
hangi desenden hangisine geçildiğini sayar ve nadir görülen geçişleri "şüpheli" sayar.
Terimleri kısaca açıklayalım:

- **SAX (sembolizasyon):** Sürekli sayıları (ör. 0.7, -1.2) birkaç harfe (a, b, c) çevirme.
  Sayı düşükse 'a', ortaysa 'b', yüksekse 'c' gibi. Bu sınırları (hangi sayı hangi harf)
  **sadece eğitim verisinden** belirliyoruz; test verisi bu sınırı değiştiremiyor (yine
  "kopya çekme"yi/leakage'i engellemek için). Bunu mekanik bir testle garanti altına aldık.
- **PAA:** Bir sinyali daha az noktaya "özetleme" (ortalamalarını alma) aracı. Bizim
  kurulumumuzda her örnek zaten bir harfe döndüğü için varsayılan olarak "olduğu gibi
  bırak" modunda; ama gerektiğinde küçültme için hazır.
- **Pattern (desen) akışı:** Harf dizisinin üzerinde 4'erli pencere kaydırıp ("abca",
  "bcab" …) desenleri çıkarma. Önemli kural: bir pencere iki farklı dosyayı birleştiremez
  (FAZ 1'deki `source_file` sınırına saygı).
- **Transition matrix (geçiş tablosu):** "Hangi desenden hangisine kaç kez geçildi?"
  sayacı. Bunu **seyrek (sparse)** tutuyoruz — yani sadece gerçekten görülen geçişleri
  saklıyoruz, boş kutuları değil; böylece bellek şişmiyor. Hiç görülmemiş bir geçişe bile
  küçük ama sıfırdan büyük bir olasılık veriyoruz (**Laplace smoothing**) ki model
  "imkânsız" demesin. Olasılıkları çarparken çok küçülüp sıfıra yuvarlanmasın diye
  **log uzayında** topluyoruz (1000 adımlık dizide bile taşma/underflow olmuyor — test ettik).
- **Unseen (görülmemiş) desen:** Testte daha önce hiç görülmemiş bir desen çıkarsa, ona en
  **benzeyen** bilinen deseni buluyoruz (harf farkı = Levenshtein mesafesi). Beraberlik
  olursa hep alfabetik ilki seçiliyor → aynı girdi her zaman aynı sonucu verir (deterministik).
- **Karar (threshold):** Eğitimde gördüğümüz geçiş olasılıklarının dağılımına bakıp en
  düşük %5'i "anomali eşiği" yapıyoruz. Test sırasında bir pencerenin geçiş olasılığı bu
  eşiğin altındaysa o pencere "anormal" sayılıp içindeki tüm satırlara aynı etiket veriliyor
  (böylece derin öğrenme modelleriyle **aynı uzunlukta** çıktı çıkıyor, adil karşılaştırma için).

Önce 25 testi yazıp commit ettik (TDD: önce "ne istiyoruz"), sonra kodu yazıp yeşile
çevirdik. **Toplam 67 test geçti, 1'i (GPU testi) atlandı.** İki commit: testler + kod.

📌 Commit: `62ff10e` · v5 — `9678cbb` · v6

---

## FAZ 3 — Başlangıç Yedeği

**Sorumlu: Efe**

### A — Testler (önce commit'le)
- [ ] `test_dl_models.py`: LSTM forward pass → çıktı şekli `(batch, n_classes)`.
- [ ] `test_dl_models.py`: 1D-CNN forward pass → aynı şekilde.
- [ ] `test_dl_models.py`: Fixed seed (42) ile iki kez eğit → aynı validation loss (reproducibility — `cudnn.deterministic=True`).
- [ ] `test_dl_models.py`: Early stopping → patience=5, val_loss 5 epoch düşmezse durur.
- [ ] `test_dl_models.py`: Sequence window mantığı → input shape `(batch, seq_len, features)` doğru, window `source_file` boundary'ye saygılı.
- [ ] `test_dl_models.py`: NaN/Inf guard → loss NaN olursa training durur, anlamlı hata mesajı.
- [ ] `test_dl_models.py`: Checkpoint save/load → model state_dict diske yazılıyor, yüklendiğinde aynı prediction veriyor.
- [ ] **Testleri commit'le.**

### B — Uygulama
- [ ] `src/models/base.py`: `BaseModel` ABC — `fit`, `predict`, `predict_proba`, `save`, `load`.
- [ ] `src/models/lstm.py`: 2-katmanlı LSTM + linear head. Hyperparam'lar config'ten (hidden_size, num_layers, dropout, learning_rate).
- [ ] `src/models/cnn1d.py`: Conv1D + BatchNorm + ReLU + MaxPool + linear head. Hyperparam'lar config'ten.
- [ ] `src/models/gru.py`: **Opsiyonel** — LSTM'in karşılığı. PDF "en az iki" diyor, üçüncü model bonus.
- [ ] `src/models/dl_trainer.py`: Ortak training loop. Inputs: model, train_loader, val_loader, config. Outputs: trained model + history (loss/metric per epoch). Seed setter + early stopping + AdamW + **NaN/Inf guard** (loss NaN ise raise) + **checkpoint** (her epoch en iyi val loss model state'i kaydet).
- [ ] Testleri çalıştır → `test-logs/faz-3.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*).

### FAZ 3 — Ne Yaptık (sade anlatım)

Bu fazda projenin **derin öğrenme modellerini** yazdık — yani veriden örüntü öğrenip
"bu an normal mi, anormal mi?" diyen "kara kutu" beyinler. Birkaç terim:

- **Model:** Veriye bakıp tahmin yapan bir matematiksel yapı. Üç tane yaptık:
  - **LSTM** ve **GRU:** Zaman serisini (sırayı) hatırlayan, "geçmiş ne oldu?"yu
    takip eden ağ türleri. Birbirinin benzeri; biri yedek/karşılaştırma için.
  - **1D-CNN:** Sinyalde kısa "şekilleri/desenleri" yakalayan ağ türü (resimdeki
    kenar bulucu gibi ama tek boyutlu sinyalde).
- **Pencere (window):** Modele tüm seriyi değil, ardışık birkaç adımlık küçük dilimler
  veriyoruz. FAZ 1'deki kuralı koruduk: bir pencere iki farklı dosyayı birleştiremez.
- **Eğitim döngüsü (trainer):** Modeli verilerle defalarca gezip yavaşça "öğreten"
  ortak motor. İçine birkaç güvenlik/kalite önlemi koyduk:
  - **Seed:** Aynı tohumla iki kez eğitince **bire bir aynı** sonuç çıkıyor
    (tekrarlanabilirlik — bilimsel rapor için şart). Bunu testle kanıtladık.
  - **Early stopping (erken durdurma):** Model artık gelişmiyorsa (5 tur boyunca
    doğrulama hatası düşmüyorsa) boşuna eğitmeyi bırakıyor.
  - **NaN guard:** Eğitimde sayılar bozulup "tanımsız" (NaN) olursa, sessizce yanlış
    öğrenmek yerine **anında durup hata veriyor**.
  - **Checkpoint:** En iyi performans veren anın model halini saklayıp sonunda ona
    geri dönüyor; ayrıca modeli diske kaydedip geri yükleyebiliyoruz (aynı tahminle).
- **Arayüz (BaseModel):** Tüm modeller (ve otomata) aynı komutları (`fit`, `predict`…)
  paylaşıyor; böylece ileride hepsini tek tip çağırabileceğiz (kod tekrarı olmadan).

Önce 10 testi yazıp commit ettik (TDD), sonra kodu yazıp yeşile çevirdik. Bu fazda
**hata çıkmadı**; sadece bir kütüphane uyarısını (`torch.load`) güvenli ayarla giderdik.
**Toplam 77 test geçti, 1'i (GPU testi) atlandı.** İki commit: testler + kod.

📌 Commit: `bdb1a6e` · v7 — `5c05f83` · v8

---

## FAZ 4 — Başlangıç Yedeği

**Sorumlu: Kerem**

### A — Testler (önce commit'le)
- [ ] `test_explainability.py`: `DecisionTrace` çıktısı JSON şemasına uyuyor (time_step, state, pattern, status, mapped_to, probability, log_probability, decision alanları zorunlu; PDF formatı + log_prob bonus).
- [ ] `test_explainability.py`: Bilinen pattern → `status=seen`, `mapped_to` field'ı null.
- [ ] `test_explainability.py`: Bilinmeyen pattern → `status=unseen`, `mapped_to` doğru.
- [ ] `test_explainability.py`: Path probability = transition'ların çarpımı (manuel hesaba eşit, log-space üzerinden hesap doğrulandı).
- [ ] `test_explainability.py`: Window-level karar → sample-level broadcast (DL ile aynı uzunlukta çıktı).
- [ ] `test_confidence.py`: Confidence skoru tanımı (path prob veya path prob percentile rank) config'te.
- [ ] `test_confidence.py`: Düşük olasılık → "Low", yüksek → "High" (eşik config'te).
- [ ] **Testleri commit'le.**

### B — Uygulama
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
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*).

### FAZ 4 — Ne Yaptık (sade anlatım)

Bu fazda otomata modelinin "neden bu kararı verdi?" sorusunu yanıtlayan **açıklanabilirlik** katmanını yazdık. Makine öğrenmesi modellerinin çoğu kararını açıklayamaz ("kara kutu"); otomatamız her kararı adım adım kayıt altına alır — bu tam da projenin temel amacı.

Terimler:

- **Karar izi (decision trace):** Modelin her zaman adımında ne gördüğünü, hangi deseni (pattern) bulduğunu, bu desene daha önce rastlayıp rastlamadığını ve geçiş olasılığının ne kadar düşük olduğunu kaydeden bir liste. Her kayıt PDF'de belirlenen zorunlu alanları içeriyor: hangi adım, hangi desen, "tanınan mı yoksa tanınmayan mı" durumu, geçiş olasılığı ve "normal mi / anormal mi" kararı.
- **Seen / Unseen (tanınan / tanınmayan):** Eğitimde görülen desenler "seen", hiç görülmemiş olanlar "unseen". Unseen desen çıkarsa en yakın tanınan desene eşleniyor (Levenshtein).
- **Confidence scorer (güven skoru):** Her karar için "bu karar ne kadar güvenilir?" diye bir not veriyor. Eğitimde görülen olasılık dağılımıyla karşılaştırıp yüzdelik sırayı hesaplıyor. Düşük olasılık → "Low" güven (şüpheli), yüksek → "High" (sıradan).
- **Görselleştirici:** İki görsel: (1) State diyagramı — hangi desenlerden hangi desenlere geçildiğini gösteren ok haritası; (2) Heatmap — geçiş olasılıklarını renkli tablo olarak sunar. Üçüncüsü opsiyonel: zamana göre karar değişimini gösteren grafik.
- **Örnek JSON'lar:** `results/decisions_samples/`'a 5 örnek karar kaydı yazıldı: 2 tanesi tanınan-normal, 2 tanesi tanınan-anomali, 1 tanesi tanınmayan desen.

Yazım sırasında küçük bir ders alındı: "tüm kayıtların log-olasılıkları toplamı path probability'ye eşit olmalı" diye bir test yazmıştım — ama sample-level yayma (broadcast) nedeniyle bu mantık çalışmıyor (aynı pencere birden fazla sample'a atanıyor). Testi düzelterek "ardışık farklı pencereler arasındaki geçiş doğru mu?" şeklinde daha sağlam bir versiyona çevirdim.

Sonuç: **15 yeni test, toplam 92 passed / 1 skipped.** İki commit: testler + uygulama.

📌 Commit: `c5f880d` · v9 — `a19c609` · v10

---

## FAZ 5 — Başlangıç Yedeği

**Sorumlu: Efe (ortak — bu glue layer)**

### A — Testler (önce commit'le)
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

### B — Uygulama
- [ ] `src/experiments/run_single.py`: Hydra @main entry. Akış: load → split → preprocess → train → evaluate → explain → save. Eğer `metrics.json` zaten varsa **skip** (resume).
- [ ] `src/experiments/run_matrix.py`: Hydra multirun script — `python run_matrix.py -m model=lstm,cnn1d,automata seed=42,123,2026,7,999 scenario=original,noise,unseen`.
- [ ] `src/data/unseen_synthesizer.py`: `synthesize_unseen(pattern_stream, corruption_rate, seed)` → sentetik unseen pattern stream (Risk #5'in Yorum B).
- [ ] `src/evaluation/metrics.py`: Tüm metric'ler tek interface, `zero_division=0`, NaN'i 0'a çek + log uyarısı.
- [ ] `src/evaluation/statistical_tests.py`: Wilcoxon (paired, model-vs-model F1 across seeds) + McNemar (prediction-level disagreement, sadece BATADAL test set'inde).
- [ ] `src/evaluation/reporters.py`: Sonuçları `results/tables/` altına CSV (mean ± std). README için Markdown tablo üretici. Predictions `parquet` formatında (source_file, row_index indeksli).
- [ ] Sanity run: 1 seed × 1 model × 1 senaryo → end-to-end çalışıyor mu?
- [ ] Testleri çalıştır → `test-logs/faz-5.txt`.
- [ ] **AGENTS.md'yi güncelle.**
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*).

### FAZ 5 — Ne Yaptık (sade anlatım)

Bu faz, daha önce yaptığımız tüm parçaları (veri okuma, otomata, derin öğrenme,
açıklama) **tek bir düğmeye** bağlayan "yapıştırıcı" katmandı. Birkaç terim:

- **Deney koşucusu (`run_single`):** "Şu veri setini al, şu modeli, şu senaryoyu
  uygula" deyince; veriyi yüklüyor → eğitim/test'e bölüyor → ölçekliyor → modeli
  eğitiyor → başarısını ölçüyor → (otomata için) kararların açıklamasını çıkarıyor →
  hepsini diske kaydediyor. Yani bir deneyi baştan sona tek çağrıyla yapıyor.
- **Resume (kaldığı yerden devam):** Bir deney bittiğinde sonucu (`metrics.json`)
  diske yazılıyor. Aynı deney tekrar istenirse, sıfırdan hesaplamak yerine kayıtlı
  sonucu okuyup geçiyor. Colab gibi yerlerde işlem yarıda kesilirse zaman kaybı olmasın diye.
- **Deney matrisi (`run_matrix`):** Tek tek değil, "şu modeller × şu tohumlar × şu
  senaryolar"ın hepsini sırayla koşturup her birini ayrı klasöre yazıyor.
- **Metrikler:** Modelin ne kadar doğru olduğunu ölçen sayılar (doğruluk, kesinlik,
  duyarlılık, F1). Hazır ve güvenilir bir kütüphaneyle (scikit-learn) birebir aynı
  çıktığını testle doğruladık. "Hiç anomali tahmin etmediyse" bölme sıfıra düşmesin
  diye güvenli (0 veriyor, NaN değil).
- **İstatistiksel testler:** İki modelin farkı "şans eseri mi, gerçek mi?" sorusunu
  yanıtlayan testler (Wilcoxon, McNemar). Sunumda "model A, B'den anlamlı derecede
  iyi" diyebilmek için.
- **Tahmin tablosu:** Her tahmini "hangi dosyanın hangi satırı" bilgisiyle saklıyoruz
  (parquet formatında). Böylece iki modelin **aynı** örnekteki kararını yan yana
  koyup karşılaştırabiliyoruz (McNemar için şart).
- **Sentetik unseen:** Test desenlerinin bir kısım harfini bilerek bozup "daha önce
  görülmemiş" desenler üretiyoruz (stress-test). Aynı tohumla hep aynı bozma → tekrarlanabilir.

Bir tasarım kararı: **açıklama (karar izi) yalnızca otomata için** üretiliyor — derin
öğrenme "kara kutu" olduğu için onun adım adım gerekçesi yok; ama başarı metrikleri
her iki model için de hesaplanıyor (adil karşılaştırma).

Önce 16 testi yazıp commit ettik (TDD), sonra kodu yazıp yeşile çevirdik. Gerçek
BATADAL verisiyle uçtan uca bir deneme (sanity) de koşturduk — çalışıyor, resume dahil.
Bu fazda **hata çıkmadı**. **Toplam 108 test geçti, 1'i (GPU) atlandı.** İki commit: testler + kod.

📌 Commit: `9b56f7e` · v11 — `b8a397a` · v12

---

## FAZ 6 — Başlangıç Yedeği

**Sorumlu: Kerem**

### A — Testler (önce commit'le)
- [ ] `test_full_pipeline.py`: SKAB + LSTM + 1 fold + 1 seed → tam pipeline error-free çalışıyor.
- [ ] `test_full_pipeline.py`: BATADAL + Automata + 1 seed → aynı.
- [ ] **Testleri commit'le.**

### B — Uygulama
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
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*).

### FAZ 6 — Ne Yaptık (sade anlatım)

Bu faz benim (Kerem). İki parçası var: (1) bütün deneylerin sonuçlarını **okuyup analiz
eden** araçlar + her şeyin uçtan uca çalıştığını kanıtlayan testler — bunları yazdım;
(2) tüm matrisin (5 farklı tohum × tüm modeller × tüm senaryolar) güçlü bir bilgisayarda
(Colab T4) koşturulması — bu **kalan adım**, GPU gerektirdiği için Colab'da yapılacak.
Terimler:

- **Tam pipeline testi:** "Veri gir → model eğit → sonucu ölç → kaydet" zincirinin
  baştan sona hatasız döndüğünü kontrol eden testler. İki kritik yolu denedik: SKAB
  (çok dosyalı, grup-bazlı bölme) + LSTM; BATADAL (zaman sıralı) + otomata. Üç senaryo
  (normal / gürültülü / görülmemiş desen) da sınandı.
- **Confusion matrix (karışıklık matrisi):** Modelin "normal"i normal, "anormal"i anormal
  bilip bilmediğini 2×2 tabloda gösteren görsel. Doğru/yanlış tahminleri sayar.
- **PR ve ROC eğrileri:** Modelin başarısını tek sayı yerine **eğri** olarak gösterir.
  Anomali oranı düşük (dengesiz) olduğu için PR eğrisi ROC'tan daha bilgilendirici; ikisini
  de çiziyoruz.
- **Baseline tablo üretici:** Tüm deney sonuçlarını toplayıp "her model her senaryoda
  ortalama ± sapma kaç F1 aldı?" tablosunu otomatik çıkaran kod. Tek tek değil, hepsini
  düzenli bir CSV'ye döküyor.
- **Wilcoxon / McNemar sürücüleri:** "A modeli B'den gerçekten mi iyi, yoksa şans mı?"
  sorusunu yanıtlayan istatistik testlerini, deney sonuçlarına otomatik uygulayan sarmalayıcılar.
- **Lokal sanity:** Gerçek SKAB ve BATADAL verisiyle, küçük (1 tohum, az tur) bir deneme
  matrisi koşturup bütün analiz araçlarının gerçek veriyle çalıştığını gördüm
  (`scripts/run_baseline_sanity.py`).

Küçük bir gözlem: sanity koşusunda (yalnızca 4 tur eğitim) BATADAL'da derin öğrenme
modelleri F1=0 verdi — çünkü veri çok dengesiz (%5 anomali) ve az turla model "hep normal"
demeyi öğreniyor; dengeli olan SKAB'da aynı LSTM F1=0.82 aldı. Bu bir **hata değil**,
az-eğitimin beklenen sonucu; gerçek (50 tur, 5 tohum) Colab koşusunda düzelecek.

Bir de ortam engeli çıktı: parquet yazmak için gereken `pyarrow` paketi bu makinede
kurulu değildi, 6 test fail oluyordu; `pip install pyarrow` ile çözüldü (bkz.
`docs/hata-kayitlari.md` HATA-004).

Sonuç: **16 yeni test, toplam 124 passed / 1 skipped.** İki commit: testler + analiz kodu.

**Full run yapıldı (Colab T4, 120 deney):** Sonuçlar tezimizi destekledi. SKAB'da (dengeli,
durağan veri) derin öğrenme güçlü (F1 ~0.83), otomata düşük (~0.12). BATADAL'da ise tersine
**otomata ~0.14, derin öğrenme ~0** ve istatistiksel olarak (McNemar p<1e-12) otomata anlamlı
biçimde üstün.

Bu "derin öğrenme bozuk" değil, çok öğretici bir **bulgu**: BATADAL'da eğitimdeki saldırılar
ile testteki saldırılar **farklı tip** (araştırmayla kanıtladık — `scripts/investigate_batadal.py`:
güçlü klasik model RandomForest de aynı şekilde sıfır veriyor, ama testin kendi içinde 0.82
alıyor → sinyal var ama train'den test'e *transfer olmuyor*). Yani derin öğrenme "gördüğü
saldırıyı" tanır; otomata ise "normalin nasıl olduğunu" öğrenip her sapmayı yakaladığı için
**daha önce hiç görülmemiş saldırılara da** dayanıyor. Bir çocuğa: "biri sadece tanıdığı
hırsızları yakalar, diğeri "evde her tuhaflığı" fark eder; yeni bir hırsız gelince ikincisi
kazanır."

Yol boyunca iki şey düzelttik: (1) `pyarrow` eksikti (HATA-004), kuruldu; (2) derin öğrenme
Colab'da bile yanlışlıkla CPU'da koşuyordu (HATA-005), `device:auto` ile GPU'ya bağlandı;
ayrıca dengesiz veri için sınıf ağırlıklandırma eklendi (yine de BATADAL'ı kurtarmadı — çünkü
sorun dengesizlik değil, genelleme; HATA-006).

Sonuç: **128 test** geçiyor; canonical tablolar + figürler repoda. İki ana commit (testler +
analiz) + Colab full-run sonuç commit'i.

📌 Commit: `3e7a757` · v13 (testler) — `85451e5` · v14 (analiz) — `0dd9ca5` · v15 (full run)

---

## FAZ 7 — Başlangıç Yedeği

**Sorumlu: Efe**

### A — Testler (önce commit'le)
- [ ] `test_param_sweep.py`: Sweep config'i okunuyor, beklenen kombinasyon sayısı üretiliyor (4×4=16).
- [ ] **Testleri commit'le.**

### B — Uygulama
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
- [ ] **Faz sonu akışı** (bkz. *Commit & Faz Akışı*).

### FAZ 7 — Ne Yaptık (sade anlatım)

Bu fazda otomata modelinin **iki ayarının** (pencere boyutu ve alfabe büyüklüğü)
sonucu nasıl etkilediğini sistematik olarak ölçtük. Birkaç terim:

- **Pencere boyutu (window):** Modelin bir "desen" sayarken kaç ardışık adıma baktığı
  (3, 4, 5 veya 6).
- **Alfabe büyüklüğü (alphabet):** Sinyali kaç farklı harfe (sembole) böldüğümüz
  (3, 4, 5 veya 6 harf). Daha çok harf = daha ince ayrım.
- **Sweep (tarama):** Bu iki ayarın tüm kombinasyonlarını (4×4=16) tek tek deneyip
  hangisinin daha iyi olduğunu görmek. Her kombinasyonu 2 veri setinde, birkaç kez
  (varyans için) koşturduk → toplam ~96 küçük deney (otomata hızlı, saniyeler sürdü).
- **State (durum) sayısı:** Modelin öğrendiği farklı desen sayısı (sözlük büyüklüğü).
- **Transition density (geçiş yoğunluğu):** Olası tüm desen-geçişlerinin ne kadarının
  gerçekten görüldüğü. Düşükse model "seyrek" — çoğu geçişi sadece bir kez görmüş.

Her kombinasyon için sonuçları **ısı haritası (heatmap)** olarak çizdik: renkli bir
tablo, hangi ayar çiftinin daha iyi F1 verdiğini bir bakışta gösteriyor. Ayrıca en iyi
ayarın otomatasının **state diyagramını** (desenler arası geçiş haritası) çizdik.

**Öğrendiklerimiz:** Pencere ve alfabe büyüdükçe model daha çok desen öğreniyor (state
sayısı artıyor) ama geçişler seyrekleşiyor. En iyi skorlar büyük ayarlarda çıktı, ama
otomatanın genel skoru yine de düşük kaldı (daha önce not ettiğimiz tek-sinyal kısıtı ve
BATADAL'ın genelleme zorluğu yüzünden). Bu yorumları README için docs/DECISIONS.md'ye yazdık.

Önce 1 testi (kombinasyon sayısı 16 mı?) yazıp commit ettik, sonra sweep kodunu yazıp
gerçek veriyle koşturduk. Bu fazda **hata çıkmadı**. **Toplam 131 test geçti, 1'i (GPU)
atlandı.** İki commit: test + sweep/sonuçlar.

📌 Commit: `5141a6f` · v16 — `d7fac92` · v17
---

## FAZ 8 — Başlangıç Yedeği

**Sorumlu: Kerem**

- [ ] `README.md` toplu yazımı (12 bölüm).
- [ ] README'yi ilgi çekici kıl (rozetler, ikonlar, Mermaid, başlık).
- [ ] Tüm görseller `results/figures/` altında, README'den linklenmiş.
- [ ] Commit dağılımı kontrol: Kerem ≈ Efe.
- [ ] Tüm `test-logs/faz-N.txt` repoda mevcut.
- [ ] `environment.yml` + README'de kurulum kontrol.
- [ ] Son sanity: pytest yeşil.
- [ ] AGENTS.md'yi güncelle.
- [ ] Final akışı.
- [ ] (Repo public yapılacaksa) Türkçe planları + PDF'leri sil — kullanıcı onayı zorunlu.
