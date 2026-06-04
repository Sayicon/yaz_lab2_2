"""FAZ 5 — İstatistiksel test (Wilcoxon, McNemar) testleri.

Wilcoxon: eşleştirilmiş (paired) iki F1 dağılımı arasında. McNemar: prediction-level
anlaşmazlık (2x2 contingency table). Referanslar scipy ile bağımsız doğrulanır.
"""
import numpy as np
import pytest
from scipy.stats import binomtest, wilcoxon

from src.evaluation.statistical_tests import mcnemar_test, wilcoxon_test


def test_wilcoxon_matches_scipy():
    a = np.array([0.80, 0.82, 0.79, 0.85, 0.81, 0.83])
    b = np.array([0.75, 0.78, 0.77, 0.80, 0.76, 0.79])
    res = wilcoxon_test(a, b)
    ref = wilcoxon(a, b)
    assert res["statistic"] == pytest.approx(ref.statistic)
    assert res["p_value"] == pytest.approx(ref.pvalue)


def test_mcnemar_exact_matches_binomtest():
    # table[[n00, n01],[n10, n11]] → b=n01=10, c=n10=4 (discordant)
    table = [[50, 10], [4, 36]]
    res = mcnemar_test(table, exact=True)
    ref = binomtest(4, 10 + 4, 0.5, alternative="two-sided").pvalue
    assert res["b"] == 10 and res["c"] == 4
    assert res["p_value"] == pytest.approx(ref)


def test_mcnemar_symmetric_table_pvalue_one():
    res = mcnemar_test([[20, 5], [5, 20]], exact=True)  # b == c → p = 1
    assert res["p_value"] == pytest.approx(1.0)
