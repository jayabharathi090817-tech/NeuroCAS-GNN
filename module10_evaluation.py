"""Module 10: Paired 5-fold CV runner (seeds 42, 123, 456, 789, 2024) and LOSO runner (4 sites × 5 seeds)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from module01_config import ExperimentConfig
from module03_data import SubjectCohort
from module04_splits import generate_loso_splits, generate_paired_cv_splits
from module05_cas_gnn import CASGNN
from module06_neurocas_gnn import NeuroCASGNN
from module07_metrics import METRIC_KEYS, compute_classification_metrics
from module08_trainer import fit_predict_inner_bagged_ensemble, fit_predict_single_fold
from module09_statistics import PairedTestResult, run_paired_significance_suite


@dataclass
class PairedCVResults:
    fold_df: pd.DataFrame
    summary_table: Dict[str, Dict[str, str]]
    cas_oof_probs: np.ndarray
    neurocas_oof_probs: np.ndarray
    neurocas_fold_curves: List[tuple[np.ndarray, np.ndarray]]
    significance: Dict[str, PairedTestResult]


@dataclass
class LOSOResults:
    seed_df: pd.DataFrame
    site_summary_df: pd.DataFrame
    macro_summary: Dict[str, tuple[float, float]]
    weighted_summary: Dict[str, float]


class PairedCVRunner:
    def __init__(self, cohort: SubjectCohort, cfg: ExperimentConfig) -> None:
        self.cohort = cohort
        self.cfg = cfg

    def run(self, verbose: bool = True) -> PairedCVResults:
        splits = generate_paired_cv_splits(
            self.cohort,
            n_splits=self.cfg.cv.n_splits,
            seeds=self.cfg.cv.seeds,
            stratify_by_site_and_label=self.cfg.cv.stratify_by_site_and_label,
        )
        cas_factory = lambda: CASGNN(
            self.cohort.num_rois, self.cohort.feature_dim, self.cohort.num_sites,
            self.cfg.model.hidden_dim, self.cfg.model.num_heads, self.cfg.model.cheb_k, self.cfg.model.dropout,
        )
        neuro_factory = lambda: NeuroCASGNN(
            self.cohort.num_rois, self.cohort.feature_dim, self.cohort.num_sites,
            self.cfg.model.hidden_dim, self.cfg.model.num_heads, self.cfg.model.cheb_k, self.cfg.model.dropout,
        )

        n_sub = self.cohort.num_subjects
        cas_oof_sum, neuro_oof_sum, counts = np.zeros(n_sub), np.zeros(n_sub), np.zeros(n_sub)
        records, curves = [], []

        for idx, sp in enumerate(splits):
            y_te = self.cohort.labels[sp.test_idx]
            cas_p, t_star = fit_predict_inner_bagged_ensemble(
                cas_factory, self.cohort, sp.train_idx, sp.test_idx, self.cfg, sp.seed * 100 + sp.fold_id, use_coral=False
            )
            neuro_p = fit_predict_single_fold(
                neuro_factory, self.cohort, sp.train_idx, sp.test_idx, self.cfg, sp.seed * 100 + sp.fold_id, use_coral=True
            )
            m05 = compute_classification_metrics(y_te, cas_p, threshold=0.50)
            mcal = compute_classification_metrics(y_te, cas_p, threshold=t_star)
            mneu = compute_classification_metrics(y_te, neuro_p, threshold=0.50)

            cas_oof_sum[sp.test_idx] += cas_p
            neuro_oof_sum[sp.test_idx] += neuro_p
            counts[sp.test_idx] += 1.0
            curves.append((y_te.copy(), neuro_p.copy()))

            row: Dict[str, float | int] = {"seed": sp.seed, "fold": sp.fold_id, "t_star": t_star}
            for k in METRIC_KEYS:
                row[f"cas_th05_{k}"] = m05[k]
                row[f"cas_cal_{k}"] = mcal[k]
                row[f"neurocas_{k}"] = mneu[k]
            records.append(row)
            if verbose:
                print(
                    f"[PairedCV {idx+1:02d}/{len(splits)}] seed={sp.seed} fold={sp.fold_id} | "
                    f"CAS(0.50) Acc={m05['accuracy']:.2f}% AUC={m05['roc_auc']:.4f} | "
                    f"NeuroCAS Acc={mneu['accuracy']:.2f}% AUC={mneu['roc_auc']:.4f}"
                )

        df = pd.DataFrame(records)
        cas_oof = cas_oof_sum / np.maximum(1.0, counts)
        neuro_oof = neuro_oof_sum / np.maximum(1.0, counts)
        m_oof = compute_classification_metrics(self.cohort.labels, cas_oof, threshold=0.50)

        summary: Dict[str, Dict[str, str]] = {}
        for k in METRIC_KEYS:
            fmt = "{:.4f} ± {:.4f}" if k == "roc_auc" else "{:.2f} ± {:.2f}"
            fmt1 = "{:.4f}" if k == "roc_auc" else "{:.2f}"
            summary[k] = {
                "cas_th05": fmt.format(df[f"cas_th05_{k}"].mean(), df[f"cas_th05_{k}"].std(ddof=1)),
                "cas_cal": fmt.format(df[f"cas_cal_{k}"].mean(), df[f"cas_cal_{k}"].std(ddof=1)),
                "cas_oof": fmt1.format(m_oof[k]),
                "neurocas": fmt.format(df[f"neurocas_{k}"].mean(), df[f"neurocas_{k}"].std(ddof=1)),
            }

        n_test = int(round(n_sub / self.cfg.cv.n_splits))
        sig = run_paired_significance_suite(
            {k: df[f"neurocas_{k}"].to_numpy() for k in METRIC_KEYS},
            {k: df[f"cas_th05_{k}"].to_numpy() for k in METRIC_KEYS},
            n_train=n_sub - n_test,
            n_test=n_test,
        )
        return PairedCVResults(df, summary, cas_oof, neuro_oof, curves, sig)


class LOSORunner:
    def __init__(self, cohort: SubjectCohort, cfg: ExperimentConfig) -> None:
        self.cohort = cohort
        self.cfg = cfg

    def run(self, verbose: bool = True) -> LOSOResults:
        neuro_factory = lambda: NeuroCASGNN(
            self.cohort.num_rois, self.cohort.feature_dim, self.cohort.num_sites,
            self.cfg.model.hidden_dim, self.cfg.model.num_heads, self.cfg.model.cheb_k, self.cfg.model.dropout,
        )
        records = []
        for sp in generate_loso_splits(self.cohort, seeds=self.cfg.cv.seeds):
            site = str(self.cohort.sites[sp.test_idx[0]])
            p = fit_predict_single_fold(
                neuro_factory, self.cohort, sp.train_idx, sp.test_idx, self.cfg, sp.seed * 100 + sp.fold_id, use_coral=True
            )
            m = compute_classification_metrics(self.cohort.labels[sp.test_idx], p, threshold=0.50)
            records.append({"site": site, "n_subjects": int(sp.test_idx.size), "seed": sp.seed, **m})
            if verbose:
                print(f"[LOSO] site={site:4s} (N={sp.test_idx.size:3d}) seed={sp.seed:4d} | Acc={m['accuracy']:.2f}% AUC={m['roc_auc']:.4f}")

        seed_df = pd.DataFrame(records)
        site_rows = []
        for site in sorted(self.cohort.site_to_id.keys(), key=lambda s: self.cohort.site_to_id[s]):
            sub = seed_df[seed_df["site"] == site]
            row: Dict[str, float | int | str] = {"site": site, "n_subjects": int(sub["n_subjects"].iloc[0])}
            for k in METRIC_KEYS:
                row[f"{k}_mean"] = float(sub[k].mean())
                row[f"{k}_sd"] = float(sub[k].std(ddof=1)) if len(sub) > 1 else 0.0
            site_rows.append(row)

        site_df = pd.DataFrame(site_rows)
        w = site_df["n_subjects"].to_numpy(dtype=np.float64)
        macro = {k: (float(site_df[f"{k}_mean"].mean()), float(site_df[f"{k}_mean"].std(ddof=1))) for k in METRIC_KEYS}
        weighted = {k: float(np.average(site_df[f"{k}_mean"].to_numpy(), weights=w)) for k in METRIC_KEYS}
        return LOSOResults(seed_df, site_df, macro, weighted)
