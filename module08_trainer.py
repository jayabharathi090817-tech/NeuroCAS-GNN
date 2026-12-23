"""Module 08: Zero-leakage trainer & 5-model inner-bagged ensemble with inner-OOF t* calibration."""

from __future__ import annotations

import copy
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from module01_config import ExperimentConfig
from module02_seeding import resolve_device, seed_everything
from module03_data import FoldPreprocessor, SubjectCohort
from module04_splits import generate_inner_cv_splits
from module05_cas_gnn import dann_lambda
from module06_neurocas_gnn import coral_loss
from module07_metrics import calibrate_threshold


@torch.no_grad()
def predict_probabilities(
    model: nn.Module, graphs: List[Data], batch_size: int, device: torch.device
) -> np.ndarray:
    model.eval()
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    probs = []
    for batch in loader:
        batch = batch.to(device)
        logits, _, _ = model(batch, grl_lambda=0.0)
        probs.append(F.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy())
    return np.concatenate(probs, axis=0)


def train_single_model(
    model: nn.Module,
    train_graphs: List[Data],
    val_graphs: List[Data],
    cfg: ExperimentConfig,
    use_coral: bool = False,
    seed: int = 42,
) -> nn.Module:
    seed_everything(seed)
    device = resolve_device(cfg.train.device)
    model = model.to(device)

    train_loader = DataLoader(train_graphs, batch_size=cfg.train.batch_size, shuffle=True)
    y_val = np.array([int(g.y.item()) for g in val_graphs], dtype=np.int64)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.train.epochs))
    ce_cls, ce_site = nn.CrossEntropyLoss(), nn.CrossEntropyLoss()

    best_auc, best_state, no_improve = -1.0, copy.deepcopy(model.state_dict()), 0
    for epoch in range(cfg.train.epochs):
        model.train()
        lam = dann_lambda(epoch / max(1, cfg.train.epochs - 1), max_lambda=1.0)
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, site_logits, g_emb = model(batch, grl_lambda=lam)
            loss = ce_cls(logits, batch.y.view(-1))
            if cfg.model.site_adv_weight > 0.0:
                loss = loss + cfg.model.site_adv_weight * ce_site(site_logits, batch.site_id.view(-1))
            if use_coral and cfg.model.coral_weight > 0.0:
                loss = loss + cfg.model.coral_weight * coral_loss(g_emb, batch.site_id.view(-1))
            loss.backward()
            if cfg.train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
        scheduler.step()

        val_probs = predict_probabilities(model, val_graphs, cfg.train.batch_size, device)
        try:
            val_auc = float(roc_auc_score(y_val, val_probs))
        except ValueError:
            val_auc = 0.5
        if val_auc > best_auc + 1e-4:
            best_auc, best_state, no_improve = val_auc, copy.deepcopy(model.state_dict()), 0
        else:
            no_improve += 1
            if no_improve >= cfg.train.patience:
                break

    model.load_state_dict(best_state)
    return model


def fit_predict_inner_bagged_ensemble(
    model_factory: Callable[[], nn.Module],
    cohort: SubjectCohort,
    outer_train_idx: np.ndarray,
    outer_test_idx: np.ndarray,
    cfg: ExperimentConfig,
    seed: int,
    use_coral: bool = False,
) -> Tuple[np.ndarray, float]:
    device = resolve_device(cfg.train.device)
    inner_splits = generate_inner_cv_splits(cohort, outer_train_idx, n_inner_folds=cfg.cv.n_inner_folds, seed=seed)

    inner_oof = np.zeros(len(outer_train_idx), dtype=np.float64)
    idx_to_pos = {int(g_idx): pos for pos, g_idx in enumerate(outer_train_idx)}
    test_accum = np.zeros(len(outer_test_idx), dtype=np.float64)

    for inner_id, (in_tr, in_val) in enumerate(inner_splits):
        prep = FoldPreprocessor().fit(cohort, in_tr)
        tr_g = prep.transform_indices(cohort, in_tr, top_k_percent=cfg.model.top_k_percent)
        val_g = prep.transform_indices(cohort, in_val, top_k_percent=cfg.model.top_k_percent)
        te_g = prep.transform_indices(cohort, outer_test_idx, top_k_percent=cfg.model.top_k_percent)

        model = train_single_model(model_factory(), tr_g, val_g, cfg, use_coral=use_coral, seed=seed * 31 + inner_id)
        for g_idx, p in zip(in_val, predict_probabilities(model, val_g, cfg.train.batch_size, device)):
            inner_oof[idx_to_pos[int(g_idx)]] = float(p)
        test_accum += predict_probabilities(model, te_g, cfg.train.batch_size, device) / len(inner_splits)

    t_star = calibrate_threshold(
        cohort.labels[outer_train_idx], inner_oof, metric=cfg.cv.threshold_metric, grid_size=cfg.cv.threshold_grid_size
    )
    return test_accum, t_star


def fit_predict_single_fold(
    model_factory: Callable[[], nn.Module],
    cohort: SubjectCohort,
    outer_train_idx: np.ndarray,
    outer_test_idx: np.ndarray,
    cfg: ExperimentConfig,
    seed: int,
    use_coral: bool = True,
) -> np.ndarray:
    device = resolve_device(cfg.train.device)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=cfg.train.val_ratio, random_state=int(seed))
    rel_tr, rel_val = next(splitter.split(outer_train_idx, cohort.labels[outer_train_idx]))
    tr_idx, val_idx = outer_train_idx[rel_tr], outer_train_idx[rel_val]
    assert np.intersect1d(tr_idx, val_idx).size == 0

    prep = FoldPreprocessor().fit(cohort, tr_idx)
    tr_g = prep.transform_indices(cohort, tr_idx, top_k_percent=cfg.model.top_k_percent)
    val_g = prep.transform_indices(cohort, val_idx, top_k_percent=cfg.model.top_k_percent)
    te_g = prep.transform_indices(cohort, outer_test_idx, top_k_percent=cfg.model.top_k_percent)

    model = train_single_model(model_factory(), tr_g, val_g, cfg, use_coral=use_coral, seed=seed)
    return predict_probabilities(model, te_g, cfg.train.batch_size, device)
