"""FAZ 5 — Sentetik unseen pattern üretimi testleri.

Test pattern'larının %X karakteri rastgele (ama seed'le deterministik) farklı bir
sembolle değiştirilir → sözlükte olmayan ("unseen") stress-test pattern'ları üretir
(Risk #5, Yorum B). Uzunluk korunur; değişen karakter orijinalden farklıdır.
"""
from src.data.unseen_synthesizer import synthesize_unseen


def test_deterministic_with_seed():
    pats = ["abca", "bcab", "cabc", "aabb"]
    a = synthesize_unseen(pats, corruption_rate=0.5, seed=42, alphabet="abc")
    b = synthesize_unseen(pats, corruption_rate=0.5, seed=42, alphabet="abc")
    c = synthesize_unseen(pats, corruption_rate=0.5, seed=7, alphabet="abc")
    assert a == b          # aynı seed → aynı çıktı
    assert a != c          # farklı seed → farklı çıktı (çok yüksek olasılık)


def test_corruption_rate_zero_is_identity():
    pats = ["abca", "bcab"]
    assert synthesize_unseen(pats, corruption_rate=0.0, seed=1, alphabet="abc") == pats


def test_corrupted_count_and_symbols():
    pats = ["aaaa"]
    out = synthesize_unseen(pats, corruption_rate=0.5, seed=3, alphabet="abc")
    diff = [(x, y) for x, y in zip(pats[0], out[0]) if x != y]
    assert len(diff) == 2                       # 4 × 0.5 = 2 pozisyon
    for x, y in diff:
        assert y in "abc" and y != x            # alfabeden ve orijinalden farklı


def test_length_preserved():
    pats = ["abc", "abcd", "ab"]
    out = synthesize_unseen(pats, corruption_rate=0.5, seed=1, alphabet="abcd")
    assert [len(p) for p in out] == [3, 4, 2]
