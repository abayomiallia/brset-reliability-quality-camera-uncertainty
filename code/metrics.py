"""metrics.py - discrimination, calibration, patient-level cluster bootstrap, selective prediction."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             roc_auc_score, roc_curve)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------- thresholds (fit on VALIDATION only)
def thr_at_sensitivity(y, p, target=0.90):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr >= target)])


def thr_youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


# ---------------------------------------------------------------- calibration
def ece_binary(y, p, n_bins=10):
    """Positive-class ECE with equal-mass bins (robust under heavy class imbalance)."""
    o = np.argsort(p)
    y, p = np.asarray(y)[o], np.asarray(p)[o]
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean())
                     for b in np.array_split(np.arange(len(p)), n_bins) if len(b)))


def ece_top_label(y, p, thr=0.5, n_bins=15):
    """Classic top-label ECE: confidence = max(p, 1-p) vs correctness of the thresholded prediction."""
    conf = np.maximum(p, 1 - p)
    correct = ((p >= thr) == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    return float(sum((idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())
                     for b in range(n_bins) if (idx == b).any()))


def fit_temperature(logits, y):
    """Single scalar T minimising validation NLL (binary / per-label logits)."""
    from scipy.optimize import minimize_scalar
    logits, y = np.ravel(logits), np.ravel(y)
    f = lambda lt: np.mean(np.logaddexp(0, logits / np.exp(lt)) - y * logits / np.exp(lt))
    return float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))


# ---------------------------------------------------------------- one-stop summary
def binary_summary(y, p, thr):
    y, p = np.asarray(y).astype(int), np.asarray(p)
    pred = (p >= thr).astype(int)
    tp, fn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 1)).sum()
    tn, fp = ((pred == 0) & (y == 0)).sum(), ((pred == 1) & (y == 0)).sum()
    two = len(np.unique(y)) == 2
    return {
        "n": len(y), "prevalence": y.mean(),
        "auroc": roc_auc_score(y, p) if two else np.nan,
        "auprc": average_precision_score(y, p) if two else np.nan,
        "sens": tp / (tp + fn) if tp + fn else np.nan,
        "spec": tn / (tn + fp) if tn + fp else np.nan,
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "brier": brier_score_loss(y, p),
        "ece": ece_binary(y, p), "ece_top": ece_top_label(y, p, thr),
        "mean_conf": float(np.maximum(p, 1 - p).mean()),
        "acc": float((pred == y).mean()),
    }


# ---------------------------------------------------------------- patient-level cluster bootstrap
def cluster_bootstrap(df: pd.DataFrame, fn, n_boot=2000, seed=0, group="patient_id") -> pd.DataFrame:
    """Resample PATIENTS with replacement. fn(df_resampled) -> dict of scalars. Returns bootstrap samples.
    For paired comparisons (model A vs B, high vs low quality) let fn return the DIFFERENCE."""
    rng = np.random.default_rng(seed)
    idx_by_patient = list(df.groupby(group).indices.values())
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx_by_patient), len(idx_by_patient))
        d = df.iloc[np.concatenate([idx_by_patient[i] for i in pick])]
        out.append(fn(d))
    return pd.DataFrame(out)


def ci(samples: pd.DataFrame, alpha=0.05):
    return samples.quantile([alpha / 2, 1 - alpha / 2]).T.rename(columns={alpha / 2: "lo", 1 - alpha / 2: "hi"})


def holm(pvals):
    p = np.asarray(pvals)
    o = np.argsort(p)
    adj = np.empty_like(p, dtype=float)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------------------------------------------------------- selective prediction
def risk_coverage(y, p, u, thr):
    """Rank by ascending uncertainty; risk = error rate among retained cases. Returns coverage, risk, AURC."""
    err = ((np.asarray(p) >= thr) != np.asarray(y)).astype(float)
    o = np.argsort(u, kind="stable")
    risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
    cov = np.arange(1, len(o) + 1) / len(o)
    return cov, risk, float(risk.mean())


def referral_table(y, p, u, thr, fracs=(0, .05, .10, .15, .20, .30)):
    """Refer the top-x% most uncertain cases; report metrics on the remaining (automated) cases."""
    y, p, u = map(np.asarray, (y, p, u))
    o = np.argsort(u, kind="stable")
    rows = []
    for f in fracs:
        keep = o[: int(round(len(o) * (1 - f)))]
        rows.append({"referred": f, **binary_summary(y[keep], p[keep], thr)})
    return pd.DataFrame(rows)
