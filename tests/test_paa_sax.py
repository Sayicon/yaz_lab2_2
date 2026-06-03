"""FAZ 2 — PAA + SAX sembolizasyonu ve window'lu pattern üretimi.

- PAA: sliding/segment ortalamaları (pyts wrapper) bilinen sinyalde doğrulanır.
- SAX `strategy=normal`: gauss quantile breakpoint'leri, alfabe {a,b,c}.
- Leakage: breakpoint'ler **train**'de fit edilir, test verisi görmez.
- Pattern stream: window=4, stride=1 ile N-3 pattern; `source_file` sınırı korunur.
- Numerosity reduction default kapalı (time alignment korunur).
"""
import numpy as np
import pytest
from scipy.stats import norm

from src.automata.paa import PAA
from src.automata.sax import SAX
from src.automata.pattern_extractor import extract_patterns


# --------------------------------------------------------------------------- PAA
def test_paa_segment_means_on_known_signal():
    # [1..8] → 4 segment, her segment 2 nokta → [1.5, 3.5, 5.5, 7.5]
    series = np.arange(1, 9, dtype=float)
    out = PAA(output_size=4).transform(series)
    assert np.allclose(out, [1.5, 3.5, 5.5, 7.5])
    assert out.shape == (4,)


def test_paa_identity_when_output_size_none():
    series = np.array([3.0, 1.0, 4.0, 1.5])
    out = PAA(output_size=None).transform(series)
    assert np.allclose(out, series)  # her örnek bir segment → identity


# --------------------------------------------------------------------------- SAX
def test_sax_normal_strategy_alphabet_and_gauss_breakpoints():
    sax = SAX(alphabet_size=3, strategy="normal")
    # normal strateji: breakpoint'ler veri-bağımsız gauss quantile'ları
    sax.fit(np.linspace(-3, 3, 100))
    assert np.allclose(sax.breakpoints_, norm.ppf([1 / 3, 2 / 3]))
    symbols = sax.transform(np.array([-2.0, 0.0, 2.0]))
    # < -0.43 → a, [-0.43, 0.43] → b, > 0.43 → c
    assert list(symbols) == ["a", "b", "c"]
    assert set(sax.transform(np.linspace(-3, 3, 50))).issubset({"a", "b", "c"})


def test_sax_breakpoints_fit_on_train_not_test():
    # Veri-bağımlı strateji ile leakage testi: test verisi breakpoint'i değiştiremez.
    sax = SAX(alphabet_size=3, strategy="uniform")
    train = np.arange(0, 10, dtype=float)          # min=0, max=9 → breakpoints [3, 6]
    sax.fit(train)
    assert np.allclose(sax.breakpoints_, [3.0, 6.0])
    before = sax.breakpoints_.copy()

    test = np.array([100.0, 200.0, -50.0])         # train aralığının çok dışında
    mapped = sax.transform(test)
    # train breakpoint'leriyle: 100>6→c, 200>6→c, -50<3→a (test'e refit edilseydi farklı olurdu)
    assert list(mapped) == ["c", "c", "a"]
    assert np.allclose(sax.breakpoints_, before)    # transform breakpoint'i değiştirmez


def test_sax_transform_requires_fit():
    sax = SAX(alphabet_size=3, strategy="uniform")
    with pytest.raises((RuntimeError, ValueError)):
        sax.transform(np.array([1.0, 2.0]))


# ------------------------------------------------------------- pattern extractor
def test_sliding_window_produces_n_minus_3_patterns():
    symbols = np.array(list("abcabcabca"))  # N=10
    stream = extract_patterns(symbols, source_file=np.array(["f"] * 10),
                              window_size=4, stride=1)
    assert len(stream.patterns) == 10 - 3          # N - window_size + 1 = N-3
    assert stream.patterns[0] == "abca"
    assert stream.patterns[1] == "bcab"
    assert all(len(p) == 4 for p in stream.patterns)


def test_patterns_respect_source_file_boundary():
    # A dosyası 5 sembol, B dosyası 5 sembol → pencere sınırı aşmamalı
    symbols = np.array(list("aaaaa") + list("bbbbb"))
    source_file = np.array(["A"] * 5 + ["B"] * 5)
    stream = extract_patterns(symbols, source_file, window_size=4, stride=1)
    # A → 5-4+1=2, B → 2 → toplam 4; hiçbir pattern 'a' ve 'b' karışımı olamaz
    assert len(stream.patterns) == 4
    for p in stream.patterns:
        assert len(set(p)) == 1                    # tek dosyadan → tek harf
    # grup etiketi de dosyayı yansıtır
    assert list(stream.groups) == ["A", "A", "B", "B"]


def test_numerosity_reduction_off_keeps_consecutive_duplicates():
    symbols = np.array(list("aaaaaa"))             # tüm pencereler "aaaa"
    src = np.array(["f"] * 6)
    off = extract_patterns(symbols, src, window_size=4, stride=1,
                           numerosity_reduction=False)
    assert off.patterns == ["aaaa", "aaaa", "aaaa"]   # tekrarlar korunur (default)
    on = extract_patterns(symbols, src, window_size=4, stride=1,
                          numerosity_reduction=True)
    assert on.patterns == ["aaaa"]                 # ardışık tekrarlar tek'e iner
