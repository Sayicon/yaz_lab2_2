"""FAZ 2 — Unseen pattern eşleme (PDF'de zorunlu).

Test sırasında sözlükte olmayan pattern, en yakın bilinen pattern'a Levenshtein
mesafesiyle eşlenir. Eşit mesafede deterministik tie-break: alfabetik ilk.
Bkz. docs/kritik-tasarim-kararlari.md (Levenshtein tie-breaking).
"""
import pytest

from src.automata.unseen_handler import map_to_nearest


def test_maps_to_single_nearest_pattern():
    # "adc" → abc(d=1), abd(d=2), xyz(d=3) → "abc"
    known = ["abc", "abd", "xyz"]
    assert map_to_nearest("adc", known) == "abc"


def test_tie_break_alphabetical_first():
    # "axc" → abc(d=1) ve aac(d=1) eşit → alfabetik ilk "aac"
    known = ["abc", "aac", "zzz"]
    assert map_to_nearest("axc", known) == "aac"


def test_tie_break_independent_of_input_order():
    # Girdi sırası karışık olsa bile sonuç deterministik (içeride sıralanır)
    a = map_to_nearest("axc", ["zzz", "abc", "aac"])
    b = map_to_nearest("axc", ["aac", "zzz", "abc"])
    c = map_to_nearest("axc", ["abc", "aac", "zzz"])
    assert a == b == c == "aac"


def test_exact_match_returns_itself():
    known = ["abc", "abd", "xyz"]
    assert map_to_nearest("abd", known) == "abd"   # distance 0


def test_empty_dictionary_raises():
    with pytest.raises(ValueError):
        map_to_nearest("abc", [])
