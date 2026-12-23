"""Module 11: Publication reporting — CSV/JSON export, IEEE Word (.docx) tables, and 300-DPI ROC figure."""

from __future__ import annotations

import json
import os

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from module01_config import ExperimentConfig
from module07_metrics import METRIC_KEYS
from module10_evaluation import LOSOResults, PairedCVResults


METRIC_LABELS = {
    "accuracy": "Accuracy (%)",
    "precision": "Precision (%)",
    "recall": "Recall / Sensitivity (%)",
    "f1": "F1-Score (%)",
    "specificity": "Specificity (%)",
    "roc_auc": "ROC-AUC",
}


def _set_cell_borders(cell, top=None, bottom=None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in [("top", top), ("bottom", bottom), ("left", None), ("right", None)]:
        el = tcBorders.find(qn(f"w:{edge}"))
        if el is not None:
            tcBorders.remove(el)
        el = OxmlElement(f"w:{edge}")
        if spec is None:
            el.set(qn("w:val"), "none")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)


def _add_booktabs_table(doc, headers, rows, col_widths) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    for j, htext in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.width = Inches(col_widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F2F4F8"/>'))
        _set_cell_borders(cell, top=("single", 12, "000000"), bottom=("single", 6, "000000"))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(htext)
        r.font.name, r.font.size, r.bold = "Times New Roman", Pt(9.5), True

    for i, rvals in enumerate(rows):
        is_last = i == len(rows) - 1
        for j, val in enumerate(rvals):
            cell = tbl.rows[i + 1].cells[j]
            cell.width = Inches(col_widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_borders(cell, bottom=("single", 12, "000000") if is_last else ("single", 2, "E0E0E0"))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            r.font.name, r.font.size = "Times New Roman", Pt(9.5)
            if is_last and val.startswith(("Mean", "Weighted")):
                r.bold = True


def export_paired_cv_report(res: PairedCVResults, cfg: ExperimentConfig, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    res.fold_df.to_csv(os.path.join(output_dir, "paired_cv_folds.csv"), index=False)
    sig_json = {k: vars(v) for k, v in res.significance.items()}
    with open(os.path.join(output_dir, "paired_cv_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": res.summary_table, "significance": sig_json}, f, indent=2)

    doc = docx.Document()
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(10)
    seeds_str = ", ".join(str(s) for s in cfg.cv.seeds)
    cap = doc.add_paragraph()
    cap.add_run("Table X. ").bold = True
    cap.add_run(
        "Zero-leakage paired five-fold stratified cross-validation comparison between CAS-GNN "
        f"(5-fold inner-bagged ensemble) and NeuroCAS-GNN across five fixed random seeds ({seeds_str})."
    )
    headers = ["Metric", "CAS-GNN v3\n(th = 0.50)", "CAS-GNN v3\n(Inner-Cal t*)", "CAS-GNN v3\n(5-Seed OOF)", "NeuroCAS-GNN\n(Proposed)"]
    rows = [
        [METRIC_LABELS[k], res.summary_table[k]["cas_th05"], res.summary_table[k]["cas_cal"], res.summary_table[k]["cas_oof"], res.summary_table[k]["neurocas"]]
        for k in METRIC_KEYS
    ]
    _add_booktabs_table(doc, headers, rows, [1.65, 1.32, 1.32, 1.25, 1.46])
    acc_s, auc_s = res.significance["accuracy"], res.significance["roc_auc"]
    rn = doc.add_paragraph().add_run(
        f"Note: Zero-leakage paired five-fold stratified CV across seeds {{{seeds_str}}}. "
        f"Paired tests (NeuroCAS-GNN vs. CAS-GNN v3 th=0.50): Accuracy NB-t p={acc_s.nb_p_value:.4f}, "
        f"Wilcoxon p={acc_s.wilcoxon_p_value:.4f}; ROC-AUC NB-t p={auc_s.nb_p_value:.4f}, Wilcoxon p={auc_s.wilcoxon_p_value:.4f}."
    )
    rn.italic, rn.font.size = True, Pt(8.5)
    docx_path = os.path.join(output_dir, "Table_PairedCV_ZeroLeakage.docx")
    doc.save(docx_path)

    # 300-DPI ROC plot
    fpr_grid = np.linspace(0.0, 1.0, 200)
    tprs = np.vstack([
        np.concatenate([[0.0], np.interp(fpr_grid[1:], *roc_curve(yt, yp)[:2])])
        for yt, yp in res.neurocas_fold_curves
    ])
    mean_tpr, std_tpr = tprs.mean(axis=0), tprs.std(axis=0)
    mean_tpr[-1] = 1.0
    m_auc = float(res.fold_df["neurocas_roc_auc"].mean())
    s_auc = float(res.fold_df["neurocas_roc_auc"].std(ddof=1))

    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=300)
    for t_i in tprs:
        ax.plot(fpr_grid, t_i, color="#2a78b5", alpha=0.14, lw=0.8)
    ax.plot(fpr_grid, mean_tpr, color="#2a78b5", lw=2.2, label=f"Mean ROC (AUC = {m_auc:.3f} ± {s_auc:.3f})")
    ax.fill_between(fpr_grid, np.clip(mean_tpr - std_tpr, 0, 1), np.clip(mean_tpr + std_tpr, 0, 1), color="#2a78b5", alpha=0.20, label="± 1 Std. Dev.")
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", lw=1.5, label="Chance (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontweight="bold")
    ax.set_title("NeuroCAS-GNN empirical ROC from subject probabilities (±1 SD)", fontweight="bold", fontsize=10)
    ax.grid(True, color="#e5e5e5", lw=0.7)
    ax.legend(loc="lower right", frameon=True, framealpha=1.0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "NeuroCAS_Empirical_ROC_300DPI.png"), dpi=300)
    plt.close(fig)
    return docx_path


def export_loso_report(res: LOSOResults, cfg: ExperimentConfig, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    res.seed_df.to_csv(os.path.join(output_dir, "loso_per_seed.csv"), index=False)
    res.site_summary_df.to_csv(os.path.join(output_dir, "loso_site_summary.csv"), index=False)

    doc = docx.Document()
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(10)
    seeds_str = ", ".join(str(s) for s in cfg.cv.seeds)
    total_n = int(res.site_summary_df["n_subjects"].sum())
    cap = doc.add_paragraph()
    cap.add_run("Table 4. ").bold = True
    cap.add_run(f"Leave-one-site-out (LOSO) performance across ABIDE-I sites (N = {total_n}; 5 seeds {{{seeds_str}}} per site split).")

    headers = ["Held-Out Site", "Accuracy (%)", "Precision (%)", "Recall /\nSensitivity (%)", "F1-Score (%)", "Specificity (%)", "ROC-AUC"]
    rows = [
        [
            f"{r['site']} (N = {int(r['n_subjects'])})",
            f"{r['accuracy_mean']:.2f} ± {r['accuracy_sd']:.2f}",
            f"{r['precision_mean']:.2f} ± {r['precision_sd']:.2f}",
            f"{r['recall_mean']:.2f} ± {r['recall_sd']:.2f}",
            f"{r['f1_mean']:.2f} ± {r['f1_sd']:.2f}",
            f"{r['specificity_mean']:.2f} ± {r['specificity_sd']:.2f}",
            f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_sd']:.4f}",
        ]
        for _, r in res.site_summary_df.iterrows()
    ]
    rows.append([
        f"Mean ± SD ({len(res.site_summary_df)} sites)",
        f"{res.macro_summary['accuracy'][0]:.2f} ± {res.macro_summary['accuracy'][1]:.2f}",
        f"{res.macro_summary['precision'][0]:.2f} ± {res.macro_summary['precision'][1]:.2f}",
        f"{res.macro_summary['recall'][0]:.2f} ± {res.macro_summary['recall'][1]:.2f}",
        f"{res.macro_summary['f1'][0]:.2f} ± {res.macro_summary['f1'][1]:.2f}",
        f"{res.macro_summary['specificity'][0]:.2f} ± {res.macro_summary['specificity'][1]:.2f}",
        f"{res.macro_summary['roc_auc'][0]:.4f} ± {res.macro_summary['roc_auc'][1]:.4f}",
    ])
    rows.append([
        f"Weighted Mean (N = {total_n})",
        f"{res.weighted_summary['accuracy']:.2f}",
        f"{res.weighted_summary['precision']:.2f}",
        f"{res.weighted_summary['recall']:.2f}",
        f"{res.weighted_summary['f1']:.2f}",
        f"{res.weighted_summary['specificity']:.2f}",
        f"{res.weighted_summary['roc_auc']:.4f}",
    ])
    _add_booktabs_table(doc, headers, rows, [1.45, 0.92, 0.92, 0.98, 0.92, 0.95, 1.06])
    docx_path = os.path.join(output_dir, "Table_LOSO_CrossSite.docx")
    doc.save(docx_path)
    return docx_path
