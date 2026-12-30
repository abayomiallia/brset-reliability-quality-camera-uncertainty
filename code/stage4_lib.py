"""stage4_lib.py - shared code for the Stage 4 analyses (uncertainty, referral, recalibration, conformal prediction).

All uncertainty measures are computed in float64 from the LOGITS saved by stage4_uncertainty.py:
  p = sigmoid(z) and q = 1 - p = sigmoid(-z) are both computed directly, so confident images keep exact, tie-free values.
  predictive entropy  H(mean p)                      (nats, binary)
  aleatoric           mean over samples of H(p_m)
  mutual information  max(H(mean p) - mean H(p_m), 0)   = epistemic part
Methods (registered): single deterministic model (entropy only), MC dropout (30 passes, one model), deep ensemble (5 seeds,
deterministic), ensemble + MC (5 x 30 samples). 'single' and 'mc_dropout' exist once per seed, so every statistic is averaged over
the 5 seeds inside each bootstrap replicate; the ensembles are single objects.
Each unit has its own prediction threshold: the validation-fixed 90%-sensitivity threshold of its own validation probabilities.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from scipy.special import expit, xlogy
from scipy.stats import rankdata

import metrics as M

METHODS = ["single", "mc_dropout", "ensemble", "ensemble_mc"]
METHOD_LABEL = {"single": "Single model", "mc_dropout": "MC dropout (30 passes)", "ensemble": "Deep ensemble (5 seeds)",
                "ensemble_mc": "Ensemble + MC (5 x 30)"}
SCORE_LABEL = {"total": "predictive entropy", "epi": "mutual information"}
# (method, score) pairs analysed; a single deterministic model has no epistemic part
COMBOS = [("single", "total"), ("mc_dropout", "total"), ("mc_dropout", "epi"), ("ensemble", "total"), ("ensemble", "epi"),
          ("ensemble_mc", "total"), ("ensemble_mc", "epi")]
REFERENCE = ("single", "total")


def H2(p, q):
    return -(xlogy(p, p) + xlogy(q, q))


def decompose_logits(Z):
    """Z: [M, N] logits of M samples -> mean probability, predictive entropy, mutual information (float64)."""
    Z = np.asarray(Z, np.float64)
    p, q = expit(Z), expit(-Z)
    pm, qm = p.mean(0), q.mean(0)
    total = H2(pm, qm)
    return pm, total, np.maximum(total - H2(p, q).mean(0), 0.0)


def auc(y, s):
    P = int(np.sum(y)); N = len(y) - P
    return np.nan if P == 0 or N == 0 else (rankdata(s)[np.asarray(y) == 1].sum() - P * (P + 1) / 2) / (P * N)


def load_split(stage4, split):
    z = np.load(Path(stage4) / f"unc_{split}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def build_units(val, test, sens=0.90):
    """-> list of unit dicts with test arrays (p, total, epi, thr) and validation probabilities (pv, total_v, epi_v)."""
    S, T = test["mc_logit"].shape[:2]
    spec = [("single", s, val["det_logit"][s][None], test["det_logit"][s][None]) for s in range(S)]
    spec += [("mc_dropout", s, val["mc_logit"][s], test["mc_logit"][s]) for s in range(S)]
    spec += [("ensemble", -1, val["det_logit"], test["det_logit"]),
             ("ensemble_mc", -1, val["mc_logit"].reshape(S * T, -1), test["mc_logit"].reshape(S * T, -1))]
    units = []
    for m, s, zv, zt in spec:
        pv, tv, ev = decompose_logits(zv); pt, tt, et = decompose_logits(zt)
        units.append(dict(method=m, seed=s, pv=pv, total_v=tv, epi_v=ev, p=pt, total=tt, epi=et,
                          thr=M.thr_at_sensitivity(val["y"], pv, sens)))
    return units


def units_of(units, method):
    return [u for u in units if u["method"] == method]


def errors(u, y):
    return ((u["p"] >= u["thr"]) != np.asarray(y).astype(bool)).astype(int)


def risk_curve(err, u):
    """risk among retained cases when the most certain are kept first (ascending uncertainty)."""
    o = np.argsort(u, kind="stable")
    risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
    return np.arange(1, len(o) + 1) / len(o), risk


def aurc(err, u):
    return float(risk_curve(err, u)[1].mean())


def pct(v):
    return tuple(np.percentile(v[~np.isnan(v)], [2.5, 97.5]))


def pval(d):
    d = d[~np.isnan(d)]
    return np.nan if len(d) == 0 else min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))


def patient_groups(patient_id):
    import pandas as pd
    return list(pd.Series(np.arange(len(patient_id))).groupby(np.asarray(patient_id)).indices.values())


def resamples(patient_id, n_boot, seed=0):
    byp = patient_groups(patient_id)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([byp[i] for i in rng.integers(0, len(byp), len(byp))])
