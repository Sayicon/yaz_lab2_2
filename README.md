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

> 🚧 **Proje geliştirme aşamasındadır.** Ayrıntılı rapor (deney sonuçları, görseller, tasarım kararları ve tartışma) proje sonunda bu dosyaya eklenecektir.
