<div align="center">

# 🔍 YazLab II · Proje 2 — Zaman Serisinde Anomali Tespiti

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&size=22&duration=3500&pause=800&center=true&vCenter=true&width=780&lines=Derin+%C3%B6%C4%9Frenme+vs+a%C3%A7%C4%B1klanabilir+otomata;LSTM+%C2%B7+1D-CNN+%C2%B7+PAA%2BSAX+otomata;SKAB+%26+BATADAL+%C3%BCzerinde+3+senaryo)](https://github.com/Sayicon/yaz_lab2_2)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Hydra](https://img.shields.io/badge/config-Hydra-1f6f93)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/status-in%20development-yellow)

<img src="https://skillicons.dev/icons?i=python,pytorch,sklearn,git,github" alt="teknoloji yığını" />

</div>

---

Kocaeli Üniversitesi Bilgisayar Mühendisliği **YazLab II** kapsamında geliştirilen bu proje, zaman serisi verilerinde anomali tespitini **iki farklı modelleme paradigmasıyla** karşılaştırır:

- 🧠 **Derin öğrenme** (LSTM, 1D-CNN) — yüksek doğruluk, sınırlı açıklanabilirlik.
- 🔬 **Olasılıksal otomata** (PAA + SAX + sliding window) — her kararın gerekçesini üreten, **tam açıklanabilir** sembolik model.

Modeller iki anomali tespit veri seti (**SKAB** ve **BATADAL**) üzerinde, üç senaryoda (orijinal · Gaussian gürültülü · görülmemiş örüntü) değerlendirilir. Çıktı yalnızca bir performans tablosu değil; her kararın olasılıksal gerekçesini (state geçişleri, path probability, güven skoru) **JSON** olarak üreten bir açıklanabilirlik modülüdür.

## 🗺️ Pipeline

```mermaid
flowchart LR
    A["Zaman Serisi<br/>SKAB · BATADAL"] --> P["Ön İşleme<br/>normalize · PCA"]
    P --> DL["🧠 Derin Öğrenme<br/>LSTM · 1D-CNN"]
    P --> AU["🔬 Olasılıksal Otomata<br/>PAA → SAX → geçiş olasılıkları"]
    DL --> E["📊 Değerlendirme<br/>F1 · Wilcoxon · McNemar"]
    AU --> E
    AU --> X["💡 Açıklanabilirlik<br/>karar trace · güven skoru"]
```

## ⚙️ Teknolojiler

`Python` · `PyTorch` · `scikit-learn` · `pyts` · `Hydra` · `pytest` · `networkx` · `matplotlib`

---

## 🚀 Kurulum

```bash
# Conda (önerilen) — lokal + Colab uyumlu
conda env create -f environment.yml
conda activate yazlab2

# veya pip
pip install -r requirements.txt
```

Hydra config'inin sağlıklı yüklendiğini doğrula:

```bash
python scripts/hydra_sanity.py model=lstm seed=123
```

## 📥 Veri Kurulumu

SKAB ve BATADAL verileri boyut/kaynak nedeniyle repoya **dahil değildir** (`.gitignore` → `data/`). Tek komutla indirilir:

```bash
python scripts/download_data.py download   # SKAB (valve1+valve2) + BATADAL Training Dataset 2
python scripts/download_data.py manifest   # indirilen dosyaların SHA256'larını yaz
python scripts/download_data.py verify     # sonradan bütünlüğü doğrula
```

Beklenen yerleşim:

```
data/
├── skab/valve1/*.csv          (16 dosya)
├── skab/valve2/*.csv          (4 dosya)
└── batadal/BATADAL_dataset04.csv
```

| Veri seti | Kaynak | Not |
|---|---|---|
| **SKAB** | `github.com/waico/SKAB` → `data/valve1`, `data/valve2` | `;` ayraçlı; 8 sensör + `anomaly`/`changepoint` |
| **BATADAL** | `batadal.net` → `BATADAL_dataset04.csv` (Training Dataset 2) | etiket `ATT_FLAG`; referans SHA256 `4746beab…7068b` |

İndirme bağlantısı çalışmazsa dosyaları elle indirip yukarıdaki yapıya koyun, sonra `verify` ile doğrulayın.

## 🔎 Veri Keşfi (EDA) — özet bulgular

`notebooks/01_data_exploration.ipynb` çıktıları (`results/tables/eda_summary.csv`):

- **SKAB:** 20 dosya / 22.472 satır, anomali oranı **~%34.8** (dosya başına %31–40, dengeli → `StratifiedGroupKFold` uygun). Sensörlerde **NaN/Inf yok**.
- **BATADAL:** 4.177 satır, 43 sensör. `ATT_FLAG ∈ {-999, 1}`, saldırı oranı **~%5.2** (219 satır) → eğitim setinde saldırı **kalıyor**, supervised yol açık (`-999` = etiketsiz → normal kabul).

> ⚠️ **Sınırlılık (BATADAL · PCA):** Tüm sensörlerde PCA'da **PC1 varyansın yalnızca ~%20.3'ünü** açıklıyor (< %25). Otomata tek bileşen (PC1) üzerinde çalıştığından bu bir bilgi kaybı riskidir; otomata sonuçları bu kısıt göz önünde yorumlanır. Derin öğrenme modelleri ise tüm sensörleri kullanır (bkz. `DECISIONS.md` #9).

---

> 🚧 **Proje geliştirme aşamasındadır.** Ayrıntılı rapor (deney sonuçları, görseller, tasarım kararları ve tartışma) proje sonunda bu dosyaya eklenecektir.
