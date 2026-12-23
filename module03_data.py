"""Module 03: ABIDE-I multimodal dataset loader, zero-leakage FoldPreprocessor, and PyG graph builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch_geometric.data import Data

from module01_config import DEFAULT_SITE_COUNTS


@dataclass
class SubjectCohort:
    fc: np.ndarray              # (N, R, R) signed functional connectivity
    sc: np.ndarray              # (N, R, R) structural connectivity
    node_features: np.ndarray   # (N, R, F) multimodal ROI features
    labels: np.ndarray          # (N,) int64 in {0, 1}
    sites: np.ndarray           # (N,) site names
    site_ids: np.ndarray        # (N,) integer site IDs
    site_to_id: Dict[str, int]

    @property
    def num_subjects(self) -> int:
        return int(self.labels.shape[0])

    @property
    def num_rois(self) -> int:
        return int(self.fc.shape[1])

    @property
    def feature_dim(self) -> int:
        return int(self.node_features.shape[2])

    @property
    def num_sites(self) -> int:
        return len(self.site_to_id)


class FoldPreprocessor:
    """Zero-leakage normalizer fitted strictly on training fold indices."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.feat_mean_: Optional[np.ndarray] = None
        self.feat_std_: Optional[np.ndarray] = None
        self.fc_mean_: Optional[np.ndarray] = None
        self.fc_std_: Optional[np.ndarray] = None
        self.sc_scale_: Optional[float] = None
        self._fitted = False

    def fit(self, cohort: SubjectCohort, train_idx: np.ndarray) -> "FoldPreprocessor":
        x_tr = cohort.node_features[train_idx]
        self.feat_mean_ = x_tr.mean(axis=0, keepdims=True)
        self.feat_std_ = x_tr.std(axis=0, keepdims=True) + self.eps

        fc_tr = cohort.fc[train_idx]
        self.fc_mean_ = fc_tr.mean(axis=0, keepdims=True)
        self.fc_std_ = fc_tr.std(axis=0, keepdims=True) + self.eps

        sc_tr = cohort.sc[train_idx]
        self.sc_scale_ = float(np.percentile(np.abs(sc_tr), 99) + self.eps)
        self._fitted = True
        return self

    def transform_subject(
        self, cohort: SubjectCohort, idx: int, top_k_percent: float = 0.20
    ) -> Data:
        if not self._fitted:
            raise RuntimeError("FoldPreprocessor must be fit on training indices first.")

        x = np.clip((cohort.node_features[idx : idx + 1] - self.feat_mean_) / self.feat_std_, -5.0, 5.0)[0].astype(np.float32)
        fc_raw = cohort.fc[idx].astype(np.float32)
        fc_z = np.clip((cohort.fc[idx : idx + 1] - self.fc_mean_) / self.fc_std_, -5.0, 5.0)[0].astype(np.float32)
        sc_norm = np.clip(cohort.sc[idx].astype(np.float32) / self.sc_scale_, 0.0, 2.0)

        r = fc_raw.shape[0]
        score = np.abs(fc_raw) + 0.5 * sc_norm
        np.fill_diagonal(score, -np.inf)

        k_edges = max(r, int(round(top_k_percent * r * (r - 1))))
        flat_idx = np.argpartition(score.ravel(), -k_edges)[-k_edges:]
        src, dst = np.unravel_index(flat_idx, (r, r))

        u = np.concatenate([src, dst, np.arange(r)])
        v = np.concatenate([dst, src, np.arange(r)])
        pairs = np.unique(np.stack([u, v], axis=1), axis=0)
        u, v = pairs[:, 0], pairs[:, 1]

        edge_index = torch.tensor(np.stack([u, v], axis=0), dtype=torch.long)
        w_fc = fc_raw[u, v]
        w_sc = sc_norm[u, v]
        edge_attr = torch.tensor(np.stack([w_fc, w_sc], axis=1), dtype=torch.float32)
        edge_weight_pos = torch.tensor(np.clip(w_fc, 0.0, None) + 0.5 * w_sc + 1e-4, dtype=torch.float32)
        edge_weight_neg = torch.tensor(np.clip(-w_fc, 0.0, None) + 1e-4, dtype=torch.float32)

        return Data(
            x=torch.tensor(x, dtype=torch.float32),
            x_fc=torch.tensor(fc_z, dtype=torch.float32),
            x_sc=torch.tensor(sc_norm, dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_weight_pos=edge_weight_pos,
            edge_weight_neg=edge_weight_neg,
            y=torch.tensor([int(cohort.labels[idx])], dtype=torch.long),
            site_id=torch.tensor([int(cohort.site_ids[idx])], dtype=torch.long),
            subject_idx=torch.tensor([int(idx)], dtype=torch.long),
            num_nodes=r,
        )

    def transform_indices(
        self, cohort: SubjectCohort, indices: Sequence[int], top_k_percent: float = 0.20
    ) -> List[Data]:
        return [self.transform_subject(cohort, int(i), top_k_percent=top_k_percent) for i in indices]


def load_cohort_npz(path: str) -> SubjectCohort:
    blob = np.load(path, allow_pickle=True)
    fc = np.asarray(blob["fc"], dtype=np.float32)
    sc = np.asarray(blob["sc"], dtype=np.float32) if "sc" in blob else np.abs(fc)
    if "node_features" in blob:
        node_features = np.asarray(blob["node_features"], dtype=np.float32)
    else:
        fc_pos = np.clip(fc, 0.0, None).mean(axis=-1, keepdims=True)
        fc_neg = np.clip(-fc, 0.0, None).mean(axis=-1, keepdims=True)
        fc_std = fc.std(axis=-1, keepdims=True)
        sc_mean = sc.mean(axis=-1, keepdims=True)
        sc_std = sc.std(axis=-1, keepdims=True)
        node_features = np.concatenate([fc_pos, fc_neg, fc_std, sc_mean, sc_std], axis=-1).astype(np.float32)

    labels = np.asarray(blob["labels"], dtype=np.int64).ravel()
    sites = np.asarray(blob["sites"], dtype=str).ravel()
    unique_sites = sorted(set(sites.tolist()))
    site_to_id = {s: i for i, s in enumerate(unique_sites)}
    site_ids = np.array([site_to_id[s] for s in sites], dtype=np.int64)

    return SubjectCohort(
        fc=fc, sc=sc, node_features=node_features,
        labels=labels, sites=sites, site_ids=site_ids, site_to_id=site_to_id,
    )


def generate_synthetic_abide_cohort(
    site_counts: Optional[Dict[str, int]] = None,
    num_rois: int = 32,
    feature_dim: int = 16,
    seed: int = 0,
) -> SubjectCohort:
    """Synthetic multi-site cohort matching ABIDE-I N=494 site distribution."""
    rng = np.random.default_rng(seed)
    counts = site_counts or DEFAULT_SITE_COUNTS
    site_to_id = {s: i for i, s in enumerate(counts.keys())}

    asd_fc = rng.normal(0.0, 0.35, size=(num_rois, num_rois))
    asd_fc = 0.5 * (asd_fc + asd_fc.T)
    np.fill_diagonal(asd_fc, 0.0)

    asd_sc = np.abs(rng.normal(0.0, 0.25, size=(num_rois, num_rois)))
    asd_sc = 0.5 * (asd_sc + asd_sc.T)
    np.fill_diagonal(asd_sc, 0.0)

    asd_feat = rng.normal(0.0, 0.50, size=(num_rois, feature_dim))

    fc_list, sc_list, feat_list, labels_list, sites_list, site_ids_list = [], [], [], [], [], []
    for s_name, n_sub in counts.items():
        s_id = site_to_id[s_name]
        site_fc_bias = rng.normal(0.0, 0.25, size=(num_rois, num_rois))
        site_fc_bias = 0.5 * (site_fc_bias + site_fc_bias.T)
        site_feat_bias = rng.normal(0.0, 0.40, size=(num_rois, feature_dim))

        y_site = np.array([0] * (n_sub // 2) + [1] * (n_sub - n_sub // 2), dtype=np.int64)
        rng.shuffle(y_site)

        for y in y_site:
            sign = 1.0 if y == 1 else -1.0
            noise_fc = rng.normal(0.0, 0.60, size=(num_rois, num_rois))
            noise_fc = 0.5 * (noise_fc + noise_fc.T)
            fc_sub = np.tanh(0.45 * sign * asd_fc + site_fc_bias + noise_fc)
            np.fill_diagonal(fc_sub, 1.0)

            noise_sc = np.abs(rng.normal(0.0, 0.40, size=(num_rois, num_rois)))
            noise_sc = 0.5 * (noise_sc + noise_sc.T)
            sc_sub = np.clip(0.35 * (y * asd_sc) + noise_sc, 0.0, 2.0)
            np.fill_diagonal(sc_sub, 0.0)

            feat_sub = 0.35 * sign * asd_feat + site_feat_bias + rng.normal(0.0, 0.85, size=(num_rois, feature_dim))
            fc_list.append(fc_sub.astype(np.float32))
            sc_list.append(sc_sub.astype(np.float32))
            feat_list.append(feat_sub.astype(np.float32))
            labels_list.append(y)
            sites_list.append(s_name)
            site_ids_list.append(s_id)

    return SubjectCohort(
        fc=np.stack(fc_list, axis=0),
        sc=np.stack(sc_list, axis=0),
        node_features=np.stack(feat_list, axis=0),
        labels=np.array(labels_list, dtype=np.int64),
        sites=np.array(sites_list, dtype=str),
        site_ids=np.array(site_ids_list, dtype=np.int64),
        site_to_id=site_to_id,
    )
