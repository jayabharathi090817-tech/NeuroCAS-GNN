"""Module 09: Paired statistical significance tests — Nadeau–Bengio corrected t-test & Wilcoxon signed-rank test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy import stats


@dataclass
class PairedTestResult:
    metric: str
    mean_diff: float
    nb_t_stat: float
    nb_p_value: float
    wilcoxon_stat: float
    wilcoxon_p_value: float
    n_pairs: int


def nadeau_bengio_corrected_ttest(
    scores_proposed: np.ndarray, scores_baseline: np.ndarray, n_train: int, n_test: int
) -> tuple[float, float]:
    diff = np.asarray(scores_proposed, dtype=np.float64) - np.asarray(scores_baseline, dtype=np.float64)
    k = diff.size
    if k < 2:
        return 0.0, 1.0
    var_d = float(diff.var(ddof=1))
    if var_d <= 1e-15:
        return 0.0, 1.0
    se = float(np.sqrt((1.0 / k + float(n_test) / float(n_train)) * var_d))
    t_stat = float(diff.mean() / se)
    return t_stat, float(2.0 * stats.t.sf(abs(t_stat), df=k - 1))


def wilcoxon_paired_test(
    scores_proposed: np.ndarray, scores_baseline: np.ndarray
) -> tuple[float, float]:
    a = np.asarray(scores_proposed, dtype=np.float64)
    b = np.asarray(scores_baseline, dtype=np.float64)
    if np.allclose(a - b, 0.0):
        return 0.0, 1.0
    res = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def run_paired_significance_suite(
    proposed_folds: Dict[str, np.ndarray],
    baseline_folds: Dict[str, np.ndarray],
    n_train: int,
    n_test: int,
) -> Dict[str, PairedTestResult]:
    out: Dict[str, PairedTestResult] = {}
    for metric in proposed_folds:
        a = np.asarray(proposed_folds[metric], dtype=np.float64)
        b = np.asarray(baseline_folds[metric], dtype=np.float64)
        nb_t, nb_p = nadeau_bengio_corrected_ttest(a, b, n_train=n_train, n_test=n_test)
        w_stat, w_p = wilcoxon_paired_test(a, b)
        out[metric] = PairedTestResult(
            metric=metric,
            mean_diff=float((a - b).mean()),
            nb_t_stat=nb_t,
            nb_p_value=nb_p,
            wilcoxon_stat=w_stat,
            wilcoxon_p_value=w_p,
            n_pairs=int(a.size),
        )
    return out
