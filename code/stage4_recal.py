"""stage4_recal.py - Stage 4, H7a: recalibration, global and per quality group. Table 19 and Figure 17.

Model: the 5-seed deep ensemble of the Stage 3 winner. Input of every calibrator: the ensemble probability p (mean of the 5 sigmoid outputs) and
its logit z = log(mean sigmoid(z_s)) - log(mean sigmoid(-z_s)). Calibrators (registered), all FITTED ON THE VALIDATION SPLIT ONLY:
  temperature : p' = sigmoid(z / T), T by validation log-loss;
  Platt       : p' = sigmoid(a z + b), unpenalised logistic regression on z;
  isotonic    : monotone step function of p, clipped to [0, 1];
each GLOBAL (all validation images) and PER QUALITY GROUP (separate calibrator for low-quality and for high-quality validation images, applied to the
test images of the same group; the group is the quality flag, known at test time). Reported on the test split, by group (all, high, low quality):
equal-mass 10-bin positive-class ECE (the project's primary ECE), Brier score, negative log-likelihood (NLL, probabilities clipped to [1e-6, 1 - 1e-6]) and (csv only) the calibration gap mean(p') - prevalence.
CIs: patient-level cluster bootstrap on the test split (2,000 replicates; calibrators are fixed after validation fitting). Differences are paired,
against GLOBAL TEMPERATURE SCALING (the usual default), with bootstrap p and Holm over the 5 other calibrators within each group and metric.
H7a: low-quality ECE under global temperature scaling, and the change from per-group Platt and per-group isotonic scaling.
The low-quality group has few positives (13 on test and 13 on validation): ECE and Brier are imprecise there, and per-group isotonic
regression is expected to overfit. These are reported, not hidden.

    !"{sys.executable}" stage4_recal.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4
Writes stage4_table19_cells.csv, stage4_table19_delta.csv, stage4_calibrators.csv, stage4_figure17.png/pdf, paper/table19_paper.*
--tables_only redraws from the csv files; --n_boot 50 for a quick test.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import metrics as M
from paper_tables import STAR, T, cell, write
from stage4_lib import load_split, pct, pval, resamples

CALS = ["uncalibrated", "temperature_global", "platt_global", "isotonic_global", "temperature_group", "platt_group", "isotonic_group"]
LAB = {"uncalibrated": "Uncalibrated ensemble", "temperature_global": "Temperature, global", "platt_global": "Platt, global",
       "isotonic_global": "Isotonic, global", "temperature_group": "Temperature, per quality group", "platt_group": "Platt, per quality group",
       "isotonic_group": "Isotonic, per quality group"}
REF = "temperature_global"
GROUPS = ["all", "high quality", "low quality"]
GLAB = {"all": "All images", "high quality": "High quality", "low quality": "Low quality"}
METRICS = ["ece", "brier", "cal_gap", "nll"]
EPS = 1e-6     # probabilities are clipped to [EPS, 1 - EPS] for the log loss (isotonic scaling can return exactly 0 or 1)


def ens_logit(Z):
    Z = np.asarray(Z, np.float64)
    return np.log(expit(Z).mean(0)) - np.log(expit(-Z).mean(0))


def fit(kind, z, p, y):
    """-> callable (z, p) -> calibrated probability; plus its parameters"""
    if kind == "temperature":
        Tm = M.fit_temperature(z, y)
        return (lambda zz, pp: expit(zz / Tm)), dict(T=Tm)
    if kind == "platt":
        lr = LogisticRegression(C=1e6, max_iter=2000).fit(z[:, None], y)
        a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return (lambda zz, pp: expit(a * zz + b)), dict(a=a, b=b)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    return (lambda zz, pp: iso.predict(pp)), dict(n_steps=int(len(np.unique(iso.predict(p)))))


def calibrate(val, test):
    zv, zt = ens_logit(val["det_logit"]), ens_logit(test["det_logit"])
    pv, pt = expit(val["det_logit"]).mean(0), expit(test["det_logit"]).mean(0)
    yv, lv, lt = val["y"].astype(int), val["low_quality"].astype(int), test["low_quality"].astype(int)
    P, params = {"uncalibrated": pt.copy()}, []
    for kind in ("temperature", "platt", "isotonic"):
        f, prm = fit(kind, zv, pv, yv)
        P[f"{kind}_global"] = np.clip(f(zt, pt), 0, 1); params.append(dict(calibrator=f"{kind}_global", group="all", n_val=len(yv), pos_val=int(yv.sum()), **prm))
        out = np.zeros(len(pt))
        for g in (0, 1):
            mv, mt = lv == g, lt == g
            f, prm = fit(kind, zv[mv], pv[mv], yv[mv])
            out[mt] = np.clip(f(zt[mt], pt[mt]), 0, 1)
            params.append(dict(calibrator=f"{kind}_group", group="low quality" if g else "high quality", n_val=int(mv.sum()), pos_val=int(yv[mv].sum()), **prm))
        P[f"{kind}_group"] = out
    return P, pd.DataFrame(params)


def stats(p, y, sel):
    yy, pp = y[sel], p[sel]
    pc = np.clip(pp, EPS, 1 - EPS)
    return [M.ece_binary(yy, pp), float(np.mean((pp - yy) ** 2)), float(pp.mean() - yy.mean()), float(-np.mean(yy * np.log(pc) + (1 - yy) * np.log(1 - pc)))]


def analyse(a, out):
    val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test")
    P, params = calibrate(val, test)
    params.to_csv(out / "stage4_calibrators.csv", index=False)
    y, low = test["y"].astype(int), test["low_quality"].astype(int)
    masks = [np.ones(len(y), bool), low == 0, low == 1]
    print(f"test: {len(y)} images, {int(y.sum())} positives; low quality {int(low.sum())} images, {int(y[low == 1].sum())} positives")
    print("fitted calibrators (validation only):\n" + params.round(4).to_string(index=False))
    def allstats(idx):
        return np.array([[stats(P[c][idx], y[idx], m[idx]) for m in masks] for c in CALS])         # [cal, group, metric]
    point = allstats(np.arange(len(y)))
    rep = np.zeros((a.n_boot,) + point.shape)
    for b, idx in enumerate(resamples(test["patient_id"], a.n_boot, a.seed)):
        rep[b] = allstats(idx)
        if (b + 1) % 250 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)
    cells, deltas = [], []
    for ci, c in enumerate(CALS):
        for gi, g in enumerate(GROUPS):
            for mi, m in enumerate(METRICS):
                lo, hi = pct(rep[:, ci, gi, mi])
                cells.append(dict(calibrator=c, group=g, metric=m, estimate=point[ci, gi, mi], ci_lo=lo, ci_hi=hi,
                                  n_img=int(masks[gi].sum()), n_pos=int(y[masks[gi]].sum())))
    ri = CALS.index(REF)
    for gi, g in enumerate(GROUPS):
        for m in ("ece", "brier", "nll"):
            mi = METRICS.index(m)
            rows = []
            for ci, c in enumerate(CALS):
                if c == REF:
                    continue
                d = rep[:, ci, gi, mi] - rep[:, ri, gi, mi]
                lo, hi = pct(d)
                rows.append(dict(calibrator=c, group=g, metric=m, delta=point[ci, gi, mi] - point[ri, gi, mi], ci_lo=lo, ci_hi=hi, p_raw=pval(d)))
            for r, q in zip(rows, M.holm([r["p_raw"] for r in rows])):
                r["p_holm"] = float(q); deltas.append(r)
    # low minus high ECE gap under global temperature scaling (H7a first part)
    gaprows = []
    for ci, c in enumerate(CALS):
        d = rep[:, ci, 2, 0] - rep[:, ci, 1, 0]
        lo, hi = pct(d)
        gaprows.append(dict(calibrator=c, group="low minus high", metric="ece", delta=point[ci, 2, 0] - point[ci, 1, 0], ci_lo=lo, ci_hi=hi, p_raw=pval(d), p_holm=np.nan))
    cd, dd = pd.DataFrame(cells), pd.DataFrame(deltas + gaprows)
    cd.to_csv(out / "stage4_table19_cells.csv", index=False); dd.to_csv(out / "stage4_table19_delta.csv", index=False)
    return cd, dd, P, test


def tables(cd, dd, out):
    (out / "paper").mkdir(parents=True, exist_ok=True)
    n = cd.drop_duplicates("group").set_index("group")
    head = ["Calibrator"] + [f"{GLAB[g]} ({int(n.loc[g, 'n_img']):,} images, {int(n.loc[g, 'n_pos'])} positives)" for g in GROUPS]
    notes = ["Test split, referable diabetic retinopathy, 5-seed deep ensemble of EfficientNet-B3 with green-channel input. All calibrators were fitted on the validation split only; "
             "per-group calibrators are fitted separately on the low-quality and the high-quality validation images. ECE: positive-class expected calibration error with 10 equal-mass bins, "
             "in percentage points. Brier score x 100. Negative log-likelihood x 100 (probabilities clipped to [1e-6, 1 - 1e-6]; isotonic scaling can return exactly 0 or 1, so its log loss is sensitive to this clipping). 95% patient-level cluster-bootstrap CIs (2,000 replicates; calibrators fixed).",
             f"{STAR} Holm-adjusted p < 0.05 for the paired difference from global temperature scaling (5 calibrators within each group and metric). "
             "The low-quality group has very few positives, so its ECE and Brier score are imprecise, and per-group isotonic regression fitted on its 13 validation positives has only a few steps and is unstable."]
    t = T("table19_paper", "Table 19. Recalibration: calibration error and Brier score by image-quality group.", head, [4.6, 4.5, 4.5, 4.5], notes)
    t.nlabel = 1; t.portrait = True
    g = lambda c, gr, m: cd[(cd["calibrator"] == c) & (cd["group"] == gr) & (cd["metric"] == m)].iloc[0]
    for letter, title, m, sc, nd in (("A", "Expected calibration error, %", "ece", 100, 2), ("B", "Brier score (x 100)", "brier", 100, 2), ("C", "Negative log-likelihood (x 100)", "nll", 100, 2)):
        t.panel(f"{letter}. {title}")
        for c in CALS:
            r = [LAB[c]]
            for gr in GROUPS:
                x = g(c, gr, m)
                r.append(cell(x["estimate"] * sc, x["ci_lo"] * sc, x["ci_hi"] * sc, nd))
            t.add(*r)
    d = lambda c, gr, m: dd[(dd["calibrator"] == c) & (dd["group"] == gr) & (dd["metric"] == m)].iloc[0]
    for letter, title, m, nd in (("D", "Change in ECE from global temperature scaling, percentage points", "ece", 2), ("E", "Change in Brier score (x 100) from global temperature scaling", "brier", 2),
                                 ("F", "Change in negative log-likelihood (x 100) from global temperature scaling", "nll", 2)):
        t.panel(f"{letter}. {title}")
        for c in CALS:
            if c == REF:
                continue
            r = [LAB[c]]
            for gr in GROUPS:
                x = d(c, gr, m)
                r.append(cell(x["delta"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, nd, mark=STAR if x["p_holm"] < 0.05 else ""))
            t.add(*r)
    write(t, out / "paper")


PCOL = {"uncalibrated": "#6B6B6B", "temperature_global": "#0072B2", "platt_group": "#D55E00", "isotonic_group": "#009E73"}


def figure17(P, test, out):
    """Reliability on log-log axes: equal-mass bins, mean predicted probability against observed frequency.
    Bins with zero observed events cannot sit on a log axis: they are drawn as hollow markers on the bottom edge."""
    y, low = test["y"].astype(int), test["low_quality"].astype(int)
    LO = 1e-3
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.6))
    for A, (gname, g) in zip(ax, (("High quality", 0), ("Low quality", 1))):
        m = low == g; npos = int(y[m].sum()); nb = 10 if npos >= 30 else 5
        A.plot([LO, 1], [LO, 1], color="0.6", ls="--", lw=1)
        nzero = 0
        for c, col in PCOL.items():
            p, yy = P[c][m], y[m]; o = np.argsort(p, kind="stable")
            bins = [b for b in np.array_split(np.arange(len(p)), nb) if len(b)]
            xs = np.array([max(p[o][b].mean(), LO) for b in bins]); fr = np.array([yy[o][b].mean() for b in bins])
            zero = fr <= 0; nzero += int(zero.sum())
            A.plot(xs, np.where(zero, LO, fr), "-", color=col, lw=1.2, alpha=0.8)
            A.plot(xs[~zero], fr[~zero], "o", color=col, ms=5, label=f"{LAB[c]} (ECE {M.ece_binary(yy, p, nb) * 100:.2f}%)")
            if zero.any():
                A.plot(xs[zero], np.full(int(zero.sum()), LO), "o", mfc="white", mec=col, ms=5)
        A.set_xscale("log"); A.set_yscale("log"); A.set_xlim(LO, 1.2); A.set_ylim(LO * 0.8, 1.2)
        A.set_title(f"{gname}: {int(m.sum())} images, {npos} positives, {nb} equal-mass bins", fontsize=9)
        A.set_xlabel("Mean predicted probability (log scale)"); A.set_ylabel("Observed frequency of referable DR (log scale)")
        A.grid(color="0.92", which="both"); A.legend(fontsize=7, frameon=False, loc="upper left")
        for sp in ("top", "right"):
            A.spines[sp].set_visible(False)
    fig.text(0.01, 0.005, "Test split. Calibrators fitted on the validation split only. Per-group = separate calibrator for the low-quality and the high-quality images. Log-log axes; "
             "hollow markers on the bottom edge\n"
             "are bins with no observed event (frequency 0 cannot be drawn on a log axis); predicted probabilities below 0.001 are drawn at 0.001. "
             "Legend ECE uses the number of bins shown. The low-quality group has very few positives.", fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage4_figure17.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default=None)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tables_only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out or a.stage4); out.mkdir(parents=True, exist_ok=True)
    if a.tables_only:
        cd, dd = pd.read_csv(out / "stage4_table19_cells.csv"), pd.read_csv(out / "stage4_table19_delta.csv")
        val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test"); P, _ = calibrate(val, test)
    else:
        cd, dd, P, test = analyse(a, out)
    tables(cd, dd, out); figure17(P, test, out)
    g = lambda c, gr, m: cd[(cd["calibrator"] == c) & (cd["group"] == gr) & (cd["metric"] == m)].iloc[0]
    print("\nECE % (95% CI) | Brier x100 | NLL x100 | calibration gap (mean p' - prevalence) x100")
    for c in CALS:
        line = f"  {LAB[c]:34s}"
        for gr in GROUPS:
            e, b, cg, nl = g(c, gr, "ece"), g(c, gr, "brier"), g(c, gr, "cal_gap"), g(c, gr, "nll")
            line += f" | {gr[:4]}: {e['estimate'] * 100:5.2f} ({e['ci_lo'] * 100:4.2f}, {e['ci_hi'] * 100:5.2f}) B {b['estimate'] * 100:5.2f} NLL {nl['estimate'] * 100:5.2f} gap {cg['estimate'] * 100:+5.2f}"
        print(line)
    print("\nChange from global temperature scaling (paired; Holm over 5 within group and metric)")
    for _, r in dd[dd["group"] != "low minus high"].iterrows():
        print(f"  {LAB[r['calibrator']]:34s} {r['group']:13s} {r['metric']:6s} {r['delta'] * 100:+6.2f} ({r['ci_lo'] * 100:+6.2f}, {r['ci_hi'] * 100:+6.2f}) p_Holm {r['p_holm']:.3f}{STAR if r['p_holm'] < 0.05 else ''}")
    print("\nECE gap, low minus high quality (percentage points)")
    for _, r in dd[dd["group"] == "low minus high"].iterrows():
        print(f"  {LAB[r['calibrator']]:34s} {r['delta'] * 100:+6.2f} ({r['ci_lo'] * 100:+6.2f}, {r['ci_hi'] * 100:+6.2f})")
    print("\nsaved Table 19 files, stage4_figure17 and csv files in", out)


if __name__ == "__main__":
    main()
