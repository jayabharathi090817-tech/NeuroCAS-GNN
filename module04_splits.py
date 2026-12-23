"""Module 04: Zero-leakage paired 5-fold stratified CV and LOSO split generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from module03_data import SubjectCohort


@dataclass(frozen=True)
class FoldSplit:
    seed: int
    fold_id: int
    split_name: str
    train_idx: np.ndarray
    test_idx: np.ndarray

    def assert_zero_leakage(self) -> None:
        overlap = np.intersect1d(self.train_idx, self.test_idx)
        if overlap.size > 0:
            raise AssertionError(f"Leakage in {self.split_name}: {overlap.size} shared subjects!")


def generate_paired_cv_splits(
    cohort: SubjectCohort,
    n_splits: int = 5,
    seeds: Sequence[int] = (42, 123, 456, 789, 2024),
    stratify_by_site_and_label: bool = True,
) -> List[FoldSplit]:
    strat_key = (
        np.array([f"{s}_{y}" for s, y in zip(cohort.sites, cohort.labels)])
        if stratify_by_site_and_label
        else cohort.labels
    )
    indices = np.arange(cohort.num_subjects)
    splits: List[FoldSplit] = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        for fold_id, (tr_idx, te_idx) in enumerate(skf.split(indices, strat_key)):
            sp = FoldSplit(
                seed=int(seed),
                fold_id=int(fold_id),
                split_name=f"seed{seed}_fold{fold_id}",
                train_idx=np.asarray(tr_idx, dtype=np.int64),
                test_idx=np.asarray(te_idx, dtype=np.int64),
            )
            sp.assert_zero_leakage()
            splits.append(sp)
    return splits


def generate_inner_cv_splits(
    cohort: SubjectCohort,
    outer_train_idx: np.ndarray,
    n_inner_folds: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    sub_labels = cohort.labels[outer_train_idx]
    skf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=int(seed))
    inner: List[Tuple[np.ndarray, np.ndarray]] = []
    for rel_tr, rel_val in skf.split(outer_train_idx, sub_labels):
        tr, val = outer_train_idx[rel_tr], outer_train_idx[rel_val]
        assert np.intersect1d(tr, val).size == 0
        inner.append((tr, val))
    return inner


def generate_loso_splits(
    cohort: SubjectCohort,
    seeds: Sequence[int] = (42, 123, 456, 789, 2024),
) -> Iterator[FoldSplit]:
    ordered_sites = sorted(cohort.site_to_id.keys(), key=lambda s: cohort.site_to_id[s])
    all_idx = np.arange(cohort.num_subjects)
    for site_idx, held_out_site in enumerate(ordered_sites):
        test_idx = all_idx[cohort.sites == held_out_site]
        train_idx = all_idx[cohort.sites != held_out_site]
        for seed in seeds:
            sp = FoldSplit(
                seed=int(seed),
                fold_id=int(site_idx),
                split_name=f"LOSO_{held_out_site}_seed{seed}",
                train_idx=train_idx.copy(),
                test_idx=test_idx.copy(),
            )
            sp.assert_zero_leakage()
            yield sp
