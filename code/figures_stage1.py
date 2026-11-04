"""figures_stage1.py - Figures 3, 4 and 5 of the plan (Stage 1), from files that already exist.

    Figure 3  ROC and precision-recall curves, mean over 5 seeds with a +/-1 SD band, validation-fixed operating point
    Figure 4  forest plot of paired differences (AUROC, AUPRC) with 95% patient-level CI and Holm p-values
    Figure 5  seed spread: every seed as a dot, mean +/- SD

Needs: <runs>/dr_<arch>_rgb_s<seed>/preds_test.csv + thr.json, and <runs>/stage1_pairwise.csv (from table3.py).
Writes PNG (300 dpi) and PDF to <runs>/figures.

    !"{sys.executable}" figures_stage1.py --runs C:/brset_runs
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import metrics as M

MODELS = {"ResNet-50": "resnet50", "DenseNet-121": "densenet121",
          "EfficientNet-B3": "efficientnet_b3", "ViT-B/16": "vit_base_patch16_224"}
COL = {"ResNet-50": "#0072B2", "DenseNet-121": "#E69F00", "EfficientNet-B3": "#009E73", "ViT-B/16": "#CC79A7"}
MARK = {"ResNet-50": "o", "DenseNet-121": "s", "EfficientNet-B3": "^", "ViT-B/16": "D"}
SEEDS = range(5)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def load(runs):
    out = {}
    for label, arch in MODELS.items():
        out[label] = []
        for s in SEEDS:
            d = Path(runs) / f"dr_{arch}_rgb_s{s}"
            te = pd.read_csv(d / "preds_test.csv")
            thr = json.load(open(d / "thr.json"))["sens90"]
            out[label].append((te["y_0"].values.astype(int), M.sigmoid(te["logit_0"].values), thr))
    return out


def save(fig, outdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(Path(outdir) / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", Path(outdir) / f"{name}.png", "and .pdf")


def panel_label(ax, text):
    ax.text(-0.12, 1.05, text, transform=ax.transAxes, fontsize=11, fontweight="bold")


# ------------------------------------------------------------------ Figure 3
def pr_on_grid(y, p, grid):
    prec, rec, _ = precision_recall_curve(y, p)
    rec_a, prec_a = rec[::-1], prec[::-1]                     # ascending recall
    idx = np.clip(np.searchsorted(rec_a, grid, side="left"), 0, len(rec_a) - 1)
    return prec_a[idx]


def figure3(data, outdir):
    fpr_g, rec_g = np.linspace(0, 1, 1001), np.linspace(0, 1, 1001)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.6))
    axin = ax1.inset_axes([0.42, 0.10, 0.54, 0.50])
    axin.set_facecolor("white")
    for label, runs in data.items():
        tprs = np.array([np.interp(fpr_g, *roc_curve(y, p)[:2]) for y, p, _ in runs])
        precs = np.array([pr_on_grid(y, p, rec_g) for y, p, _ in runs])
        for ax, x, arr in ((ax1, fpr_g, tprs), (ax2, rec_g, precs), (axin, fpr_g, tprs)):
            m, s = arr.mean(0), arr.std(0, ddof=1)
            ax.plot(x, m, color=COL[label], lw=1.4, label=label)
            ax.fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=COL[label], alpha=0.2, lw=0)
        sens = np.mean([((p >= t) & (y == 1)).sum() / (y == 1).sum() for y, p, t in runs])
        spec = np.mean([((p < t) & (y == 0)).sum() / (y == 0).sum() for y, p, t in runs])
        ppv = np.mean([((p >= t) & (y == 1)).sum() / max((p >= t).sum(), 1) for y, p, t in runs])
        for ax in (ax1, axin):
            ax.plot(1 - spec, sens, MARK[label], color=COL[label], mec="black", ms=5.5, zorder=5)
        ax2.plot(sens, ppv, MARK[label], color=COL[label], mec="black", ms=5.5, zorder=5)
    ax1.plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8)
    ax1.set_xlabel("False-positive rate"); ax1.set_ylabel("True-positive rate (sensitivity)")
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.0)
    axin.set_xlim(0, 0.1); axin.set_ylim(0.7, 1.0); axin.tick_params(labelsize=7)
    _, connectors = ax1.indicate_inset_zoom(axin, edgecolor="grey")
    for c in connectors:
        c.set_visible(False)
    prev = np.mean([y.mean() for y, _, _ in data["ResNet-50"]])
    ax2.axhline(prev, color="grey", ls=":", lw=0.8)
    ax2.set_xlabel("Recall (sensitivity)"); ax2.set_ylabel("Precision (PPV)")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.02)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.32), frameon=False)
    panel_label(ax1, "a"); panel_label(ax2, "b")
    fig.text(0.5, -0.03, "Lines: mean of 5 seeds; bands: \u00b11 SD across seeds; markers: validation-fixed 90%-sensitivity "
             "threshold; dotted: chance.", ha="center", fontsize=7.5)
    fig.tight_layout()
    save(fig, outdir, "figure3_roc_pr")


# ------------------------------------------------------------------ Figure 4
def figure4(runs, outdir):
    pw = pd.read_csv(Path(runs) / "stage1_pairwise.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, metric, title in zip(axes, ("auroc", "auprc"), ("AUROC", "AUPRC")):
        d = pw[pw.metric == metric].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        for yi, r in zip(y, d.itertuples()):
            sig = r.p_holm < 0.05
            ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color="black", lw=1.2)
            ax.plot(r.diff_a_minus_b, yi, "s", ms=6, color="black" if sig else "white", mec="black", zorder=4)
            ax.text(1.02, yi, f"p = {r.p_holm:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7.5)
        ax.axvline(0, color="grey", ls="--", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{a} \u2212 {b}" for a, b in zip(d.model_a, d.model_b)])
        ax.set_xlabel(f"Difference in {title} (95% patient-level CI)")
        ax.set_title(title)
    panel_label(axes[0], "a"); panel_label(axes[1], "b")
    fig.text(0.5, -0.04, "Filled squares: Holm-adjusted p < 0.05; p-values are Holm-adjusted within each metric "
             "(6 comparisons).", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.55)
    save(fig, outdir, "figure4_forest")


# ------------------------------------------------------------------ Figure 5
def figure5(data, outdir):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0))
    rng = np.random.default_rng(0)
    for ax, (key, title) in zip(axes, (("auroc", "AUROC"), ("auprc", "AUPRC"), ("sens", "Sensitivity"))):
        for i, (label, runs) in enumerate(data.items()):
            if key == "auroc":
                v = [roc_auc_score(y, p) for y, p, _ in runs]
            elif key == "auprc":
                v = [average_precision_score(y, p) for y, p, _ in runs]
            else:
                v = [((p >= t) & (y == 1)).sum() / (y == 1).sum() for y, p, t in runs]
            v = np.array(v)
            ax.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, "o", color=COL[label], ms=4, alpha=0.9)
            ax.errorbar(i + 0.3, v.mean(), yerr=v.std(ddof=1), fmt="_", color="black", capsize=3, ms=10, lw=1.2)
        if key == "sens":
            ax.axhline(0.90, color="grey", ls="--", lw=0.8)
        ax.set_xticks(range(len(data)))
        ax.set_xticklabels(list(data), rotation=30, ha="right")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("Test set value")
    panel_label(axes[0], "a"); panel_label(axes[1], "b"); panel_label(axes[2], "c")
    fig.text(0.5, -0.04, "Coloured dots: individual seeds; black bar: mean \u00b1 SD (5 seeds); dashed: 90% sensitivity target (threshold fixed on validation).",
             ha="center", fontsize=7.5)
    fig.tight_layout()
    save(fig, outdir, "figure5_seed_spread")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    outdir = Path(a.runs) / "figures"
    outdir.mkdir(exist_ok=True)
    data = load(a.runs)
    figure3(data, outdir)
    figure4(a.runs, outdir)
    figure5(data, outdir)


if __name__ == "__main__":
    main()
