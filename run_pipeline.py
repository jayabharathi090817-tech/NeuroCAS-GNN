"""Main Runner: Runs module01 through module11 end-to-end (Paired 5-Fold CV + LOSO + IEEE Reporting)."""

from __future__ import annotations

import argparse

from module01_config import ExperimentConfig
from module03_data import generate_synthetic_abide_cohort, load_cohort_npz
from module10_evaluation import LOSORunner, PairedCVRunner
from module11_reporting import export_loso_report, export_paired_cv_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run flat module01-module11 CAS-GNN & NeuroCAS-GNN pipeline.")
    p.add_argument("--mode", choices=["demo", "paired_cv", "loso", "all"], default="demo")
    p.add_argument("--data-path", type=str, default=None, help="Path to ABIDE-I .npz file.")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(output_dir=args.output_dir)
    cfg.train.device = args.device

    if args.mode == "demo":
        cfg.train.epochs = args.epochs or 3
        cfg.train.patience = 2
        cfg.model.hidden_dim = 24
        cfg.cv.n_inner_folds = 2
        cohort = generate_synthetic_abide_cohort(num_rois=24, feature_dim=12, seed=0)
    else:
        if args.epochs is not None:
            cfg.train.epochs = args.epochs
        cohort = load_cohort_npz(args.data_path) if args.data_path else generate_synthetic_abide_cohort(seed=0)

    print(f"Cohort ready: N={cohort.num_subjects}, ROIs={cohort.num_rois}, Sites={cohort.site_to_id}")

    if args.mode in ("demo", "paired_cv", "all"):
        res = PairedCVRunner(cohort, cfg).run(verbose=True)
        path = export_paired_cv_report(res, cfg, cfg.output_dir)
        print("Saved Paired-CV report:", path)

    if args.mode in ("demo", "loso", "all"):
        res_loso = LOSORunner(cohort, cfg).run(verbose=True)
        path_loso = export_loso_report(res_loso, cfg, cfg.output_dir)
        print("Saved LOSO report:", path_loso)


if __name__ == "__main__":
    main()
