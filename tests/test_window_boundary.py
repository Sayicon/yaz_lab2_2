"""FAZ 1 — Sliding window'un source_file sınırını aşmadığının testi.

SKAB'da farklı CSV'ler concat edilir; bir pencere iki farklı dosyayı
kapsayamaz (yapay pattern olur). `windowed_view` dosya değişim noktasında
pencere üretmez (bkz. docs/kritik-tasarim-kararlari.md).
"""
import numpy as np

from src.data.splits import windowed_view


def test_windows_do_not_cross_source_file_boundary():
    # A dosyası 6 satır, B dosyası 5 satır → toplam 11.
    X = np.arange(11 * 2, dtype=float).reshape(11, 2)
    source_file = np.array(["A"] * 6 + ["B"] * 5)
    w = 4
    view = windowed_view(X, source_file, window_size=w, stride=1)
    # her pencere tek bir dosyaya ait olmalı
    for s in view.starts:
        assert len(set(source_file[s:s + w])) == 1
    # beklenen pencere sayısı: A → 6-4+1=3, B → 5-4+1=2 → 5
    assert len(view.starts) == 5
    assert view.windows.shape == (5, w, 2)


def test_no_window_when_file_shorter_than_window():
    X = np.arange(3 * 2, dtype=float).reshape(3, 2)
    source_file = np.array(["A", "A", "B"])  # A=2, B=1, window=4 → hiç pencere yok
    view = windowed_view(X, source_file, window_size=4, stride=1)
    assert len(view.starts) == 0
    assert view.windows.shape[0] == 0


def test_window_stride_within_single_file():
    X = np.arange(10, dtype=float).reshape(10, 1)
    source_file = np.array(["A"] * 10)
    view = windowed_view(X, source_file, window_size=3, stride=2)
    # geçerli start: s+3 <= 10 → s ≤ 7 → 0,2,4,6
    assert list(view.starts) == [0, 2, 4, 6]


def test_window_content_matches_source_rows():
    X = np.arange(8, dtype=float).reshape(8, 1)
    source_file = np.array(["A"] * 4 + ["B"] * 4)
    view = windowed_view(X, source_file, window_size=2, stride=1)
    # A: starts 0,1,2 ; B: starts 4,5,6 → 6 pencere (3,4 sınırı atlanır)
    assert list(view.starts) == [0, 1, 2, 4, 5, 6]
    # ilk pencerenin içeriği X[0:2]
    assert np.array_equal(view.windows[0], X[0:2])
