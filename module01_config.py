"""Module 01: Configuration dataclasses for CAS-GNN and NeuroCAS-GNN paired CV & LOSO."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


DEFAULT_SEEDS: Tuple[int, ...] = (42, 123, 456, 789, 2024)
DEFAULT_SITE_COUNTS: Dict[str, int] = {
    "NYU": 183,
    "UM": 141,
    "UCLA": 90,
    "USM": 80,
}


@dataclass
class CVConfig:
    n_splits: int = 5
    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    n_inner_folds: int = 5
    threshold_grid_size: int = 81
    threshold_metric: str = "f1"  # 'f1' or 'youden'
    stratify_by_site_and_label: bool = True


@dataclass
class ModelConfig:
    hidden_dim: int = 64
    num_heads: int = 4
    cheb_k: int = 2
    dropout: float = 0.3
    top_k_percent: float = 0.20
    site_adv_weight: float = 0.15
    coral_weight: float = 0.05


@dataclass
class TrainingConfig:
    epochs: int = 60
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 12
    grad_clip: float = 2.0
    val_ratio: float = 0.15
    device: str = "auto"  # 'auto', 'cpu', or 'cuda'


@dataclass
class ExperimentConfig:
    cv: CVConfig = field(default_factory=CVConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)
    output_dir: str = "outputs"
    num_rois_demo: int = 32
    feature_dim_demo: int = 16
