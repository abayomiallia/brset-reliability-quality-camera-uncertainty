"""stage4_errors.py - Stage 4, H6a: do ensemble uncertainties detect errors and low-quality images? Tables 16 and 17, Figures 14 and 15.

Test split; predictions use each model's validation-fixed 90%-sensitivity threshold; an ERROR is a wrong thresholded decision.
For every (method, uncertainty score) pair (see stage4_lib.py) the script reports
  error-detection AUROC   AUROC of the uncertainty for separating wrong from correct decisions
  AURC                    area under the risk-coverage curve (mean error rate among the most certain k images, over all k); lower is better
  low-quality detection   AUROC of the uncertainty for separating low-quality from high-quality images
  mean uncertainty, error rate, by quality group (all, high, low)
95% CIs: patient-level cluster bootstrap (2,000 replicates; the same resample for every method, score and group; statistics of 'single' and
'mc_dropout' are averaged over the 5 seeds inside each replicate). Differences from the reference (single model, predictive entropy) are
paired, with bootstrap p and Holm correction over the 6 comparisons within each metric; the H6a comparison is the ensemble mutual
information (and predictive entropy) against the single-model entropy. Groups with fewer than 30 errors are descriptive only for
error-detection AUROC and AURC (no CI), because the number of errors, not images, limits the precision.

    !"{sys.executable}" stage4_errors.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4
Writes stage4_table16_cells.csv, stage4_table16_delta.csv, stage4_table17_cells.csv, stage4_figure14/15.png/pdf, paper/table16_paper.* and table17_paper.*
--tables_only redraws from the csv files (figures need the npz files and are always redrawn); --n_boot 50 for a quick test.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metrics as M
from paper_tables import DAG, STAR, T, cell, write
from stage4_lib import (COMBOS, METHOD_LABEL, REFERENCE, SCORE_LABEL, aurc, auc, build_units, errors, load_split, pct, pval, resamples,
                        risk_curve, units_of)

GROUPS = ["all", "high quality", "low quality"]
GLAB = {"all": "All images", "high quality": "High quality", "low quality": "Low quality"}
STATS = ["err_auroc", "aurc", "mean_unc", "err_rate", "n_err", "lowq_auroc"]
MIN_ERR = 30


def unit_stats(u, score, y, low, idx):
    """statistics of one unit on the test rows idx, for the 3 groups -> array [3, len(STATS)]"""
    out = np.full((3, len(STATS)), np.nan)
    err, unc = errors(u, y)[idx], u[score][idx]
    lq = low[idx]
    for gi, sel in enumerate([np.ones(len(idx), bool), lq == 0, lq == 1]):
        if sel.sum() == 0:
            continue
        e, v = err[sel], unc[sel]
        out[gi, 3], out[gi, 4], out[gi, 2] = e.mean(), e.sum(), v.mean()
        if 0 < e.sum() < len(e):
            out[gi, 0] = auc(e, v); out[gi, 1] = aurc(e, v)
        elif e.sum() == 0:
            out[gi, 1] = 0.0
    out[0, 5] = auc(lq, unc)
    return out


def combo_stats(units, combo, y, low, idx):
    m, score = combo
    return np.stack([unit_stats(u, score, y, low, idx) for u in units_of(units, m)])      # [units, 3, stats]


def analyse(a, out):
    val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test")
    units = build_units(val, test)
    y, low = test["y"].astype(int), test["low_quality"].astype(int)
    n_units = {m: len(units_of(units, m)) for m in {c[0] for c in COMBOS}}
    print(f"test: {len(y)} images, {len(set(test['patient_id']))} patients, {int(low.sum())} low quality, {int(y.sum())} positives; units {n_units}")
    point_u = {c: combo_stats(units, c, y, low, np.arange(len(y))) for c in COMBOS}        # per unit
    rep = np.zeros((a.n_boot, len(COMBOS), 3, len(STATS)))
    with np.errstate(all="ignore"):
        for b, idx in enumerate(resamples(test["patient_id"], a.n_boot, a.seed)):
            for ci, c in enumerate(COMBOS):
                rep[b, ci] = np.nanmean(combo_stats(units, c, y, low, idx), 0)
            if (b + 1) % 250 == 0:
                print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)
    cells, deltas = [], []
    for ci, c in enumerate(COMBOS):
        pu = point_u[c]
        for gi, g in enumerate(GROUPS):
            n_err = float(np.nanmean(pu[:, gi, 4]))
            n_img = int(len(y) if g == "all" else (low == (g == "low quality")).sum())
            cells.append(dict(method=c[0], score=c[1], group=g, stat="n_img", estimate=n_img, ci_lo=np.nan, ci_hi=np.nan, seed_sd=np.nan,
                              descriptive_only=False, mean_errors=n_err))
            for si, s in enumerate(STATS):
                if s == "lowq_auroc" and g != "all":
                    continue
                est = float(np.nanmean(pu[:, gi, si]))
                desc = s in ("err_auroc", "aurc") and n_err < MIN_ERR
                lo, hi = (np.nan, np.nan) if desc else pct(rep[:, ci, gi, si])
                sd = float(np.nanstd(pu[:, gi, si], ddof=1)) if pu.shape[0] > 1 else np.nan
                cells.append(dict(method=c[0], score=c[1], group=g, stat=s, estimate=est, ci_lo=lo, ci_hi=hi, seed_sd=sd,
                                  descriptive_only=desc, mean_errors=n_err))
    ref = COMBOS.index(REFERENCE)
    for s in ("err_auroc", "aurc", "lowq_auroc"):
        si = STATS.index(s); rows = []
        for ci, c in enumerate(COMBOS):
            if c == REFERENCE:
                continue
            d = rep[:, ci, 0, si] - rep[:, ref, 0, si]
            est = float(np.nanmean(point_u[c][:, 0, si]) - np.nanmean(point_u[REFERENCE][:, 0, si]))
            lo, hi = pct(d)
            rows.append(dict(method=c[0], score=c[1], stat=s, delta=est, ci_lo=lo, ci_hi=hi, p_raw=pval(d)))
        for r, q in zip(rows, M.holm([r["p_raw"] for r in rows])):
            r["p_holm"] = float(q); deltas.append(r)
    # low:high ratio of mean uncertainty
    ratio = []
    mu = STATS.index("mean_unc")
    for ci, c in enumerate(COMBOS):
        r = rep[:, ci, 2, mu] / rep[:, ci, 1, mu]
        est = float(np.nanmean(point_u[c][:, 2, mu]) / np.nanmean(point_u[c][:, 1, mu]))
        lo, hi = pct(r)
        ratio.append(dict(method=c[0], score=c[1], group="ratio low:high", stat="mean_unc", estimate=est, ci_lo=lo, ci_hi=hi,
                          seed_sd=np.nan, descriptive_only=False, mean_errors=np.nan))
    cd = pd.concat([pd.DataFrame(cells), pd.DataFrame(ratio)], ignore_index=True)
    dd = pd.DataFrame(deltas)
    cd.to_csv(out / "stage4_table16_cells.csv", index=False); dd.to_csv(out / "stage4_table16_delta.csv", index=False)
    pd.DataFrame([dict(n_img=len(y), n_pat=len(set(test["patient_id"])), n_low=int(low.sum()), n_pos=int(y.sum()),
                       **{f"mean_errors_{m}": float(np.mean([errors(u, y).sum() for u in units_of(units, m)])) for m in n_units})]
                 ).to_csv(out / "stage4_table16_counts.csv", index=False)
    return cd, dd, units, test


# ------------------------------------------------------------------ tables
def get(cd, c, g, s):
    x = cd[(cd["method"] == c[0]) & (cd["score"] == c[1]) & (cd["group"] == g) & (cd["stat"] == s)]
    return x.iloc[0]


def tables(cd, dd, out):
    (out / "paper").mkdir(parents=True, exist_ok=True)
    name = lambda c: f"{METHOD_LABEL[c[0]]}, {SCORE_LABEL[c[1]]}"
    notes = ["Test split, referable diabetic retinopathy, EfficientNet-B3 with green-channel input (Stage 3 winner). An error is a wrong decision at the validation-fixed "
             "90%-sensitivity threshold of the model concerned. Error-detection AUROC: how well the uncertainty separates wrong from correct decisions. AURC: area under the "
             "risk-coverage curve, in percentage points, lower is better. Low-quality detection: AUROC of the uncertainty for separating low-quality from high-quality images. "
             "Single model and MC dropout: mean over 5 seeds. 95% patient-level cluster-bootstrap CIs (2,000 replicates, the same resample for every row).",
             f"{STAR} Holm-adjusted p < 0.05 for the paired difference from the single-model entropy (6 comparisons within each metric). "
             "H6a: ensemble mutual information (and entropy) versus single-model entropy."]
    t = T("table16_paper", "Table 16. Uncertainty methods: detection of errors and of low-quality images.",
          ["Method, uncertainty score", "Error-detection AUROC", "AURC (x100)", "Low-quality detection AUROC"], [5.4, 4.2, 4.0, 4.2], notes)
    t.nlabel = 1; t.portrait = True
    t.panel("A. Value")
    for c in COMBOS:
        r = [name(c)]
        for s, sc in (("err_auroc", 1), ("aurc", 100), ("lowq_auroc", 1)):
            x = get(cd, c, "all", s)
            r.append(cell(x["estimate"] * sc, x["ci_lo"] * sc, x["ci_hi"] * sc, 3 if sc == 1 else 2, desc=bool(x["descriptive_only"])))
        t.add(*r)
    t.panel("B. Change from the single-model predictive entropy")
    for c in COMBOS:
        if c == REFERENCE:
            continue
        r = [name(c)]
        for s, sc in (("err_auroc", 1), ("aurc", 100), ("lowq_auroc", 1)):
            d = dd[(dd["method"] == c[0]) & (dd["score"] == c[1]) & (dd["stat"] == s)].iloc[0]
            r.append(cell(d["delta"] * sc, d["ci_lo"] * sc, d["ci_hi"] * sc, 3 if sc == 1 else 2, mark=STAR if d["p_holm"] < 0.05 else ""))
        t.add(*r)
    write(t, out / "paper")
    notes2 = ["Test split; same models and conventions as Table 16. Images / errors: test images and wrong decisions (mean over seeds for the single model). "
              "Mean uncertainty is in nats x 100. Low:high ratio: mean uncertainty on low-quality images divided by that on high-quality images.",
              f"{DAG} Fewer than {MIN_ERR} errors: error-detection AUROC and AURC are descriptive only (no CI). Low quality is defined as at least one unsatisfactory flag. "
              "Group-level CIs are not adjusted for multiplicity (exploratory)."]
    t2 = T("table17_paper", "Table 17. Uncertainty by image-quality group: level, error rate and error detection.",
           ["Group", "Images / errors", "Error rate, %", "Mean uncertainty (nats x 100)", "Error-detection AUROC", "AURC (x100)"],
           [3.0, 2.3, 2.5, 3.6, 3.6, 3.0], notes2)
    t2.nlabel = 1; t2.portrait = True
    for letter, c in zip("ABC", [("single", "total"), ("ensemble", "total"), ("ensemble", "epi")]):
        t2.panel(f"{letter}. {name(c)}")
        for g in GROUPS:
            ne, nimg = get(cd, c, g, "n_err")["estimate"], get(cd, c, g, "n_img")["estimate"]
            x = {s: get(cd, c, g, s) for s in ("err_rate", "mean_unc", "err_auroc", "aurc")}
            r = [GLAB[g], f"{nimg:,.0f} / {ne:.0f}"]
            r += [cell(x["err_rate"]["estimate"] * 100, x["err_rate"]["ci_lo"] * 100, x["err_rate"]["ci_hi"] * 100, 2),
                  cell(x["mean_unc"]["estimate"] * 100, x["mean_unc"]["ci_lo"] * 100, x["mean_unc"]["ci_hi"] * 100, 2),
                  cell(x["err_auroc"]["estimate"], x["err_auroc"]["ci_lo"], x["err_auroc"]["ci_hi"], 3, desc=bool(x["err_auroc"]["descriptive_only"])),
                  cell(x["aurc"]["estimate"] * 100, x["aurc"]["ci_lo"] * 100, x["aurc"]["ci_hi"] * 100, 2, desc=bool(x["aurc"]["descriptive_only"]))]
            t2.add(*r)
        x = get(cd, c, "ratio low:high", "mean_unc")
        t2.add("Low:high ratio", "", "", cell(x["estimate"], x["ci_lo"], x["ci_hi"], 2), "", "")
    write(t2, out / "paper")


# ------------------------------------------------------------------ figures
COLORS = {"single": "#D55E00", "ensemble_total": "#0072B2", "ensemble_epi": "#009E73"}


def figure14(units, test, out):
    y, low = test["y"].astype(int), test["low_quality"].astype(int)
    ens = units_of(units, "ensemble")[0]; err = errors(ens, y)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.2))
    cats = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for A, (score, title) in zip(ax, (("total", "Ensemble predictive entropy"), ("epi", "Ensemble mutual information"))):
        rng = np.random.default_rng(0); data, labs = [], []
        for q, e in cats:
            m = (low == q) & (err == e)
            data.append(np.log10(ens[score][m] + 1e-10)); labs.append(f"{'Low' if q else 'High'} quality,\n{'wrong' if e else 'correct'}\n(n = {int(m.sum())})")
        bp = A.boxplot(data, widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color="black"))
        for k, box in enumerate(bp["boxes"]):
            box.set(facecolor="#E8E6E1", edgecolor="0.4"); 
        for k, d in enumerate(data):
            A.scatter(k + 1 + rng.uniform(-0.18, 0.18, len(d)), d, s=6 if cats[k][1] == 0 else 18, alpha=0.35 if cats[k][1] == 0 else 0.9,
                      color="#0072B2" if cats[k][1] == 0 else "#D55E00", linewidths=0, zorder=3)
        A.set_xticks(range(1, 5)); A.set_xticklabels(labs, fontsize=8)
        A.set_ylabel("log10(uncertainty + 1e-10), nats"); A.set_title(title, fontsize=10)
        A.grid(axis="y", color="0.9"); A.set_axisbelow(True)
        for s in ("top", "right"):
            A.spines[s].set_visible(False)
    fig.text(0.01, 0.005, "Test split. Wrong = wrong decision at the validation-fixed 90%-sensitivity threshold of the ensemble. Box: median and interquartile range; points: images.\n"
             "Mutual information is exactly 0 for some images (shown at -10).", fontsize=7.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage4_figure14.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def figure15(units, test, out):
    y, low = test["y"].astype(int), test["low_quality"].astype(int)
    series = {"Single model, entropy (mean of 5 seeds)": ("#D55E00", [(u, "total") for u in units_of(units, "single")]),
              "Ensemble, predictive entropy": ("#0072B2", [(units_of(units, "ensemble")[0], "total")]),
              "Ensemble, mutual information": ("#009E73", [(units_of(units, "ensemble")[0], "epi")])}
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=False)
    for A, (g, sel) in zip(ax, [("All images", np.ones(len(y), bool)), ("High quality", low == 0), ("Low quality", low == 1)]):
        for lab, (col, lst) in series.items():
            curves = [risk_curve(errors(u, y)[sel], u[sc][sel]) for u, sc in lst]
            cov = curves[0][0]; risk = np.mean([c[1] for c in curves], 0)
            A.plot(cov, risk * 100, color=col, lw=1.6, label=lab)
        ne = np.mean([errors(u, y)[sel].sum() for u in units_of(units, "single")])
        A.set_title(f"{g} ({int(sel.sum())} images, {ne:.0f} errors)" + (" (descriptive)" if ne < MIN_ERR else ""), fontsize=9)
        A.set_xlabel("Coverage (share of images kept, most certain first)"); A.grid(color="0.92")
        for s in ("top", "right"):
            A.spines[s].set_visible(False)
    ax[0].set_ylabel("Error rate among kept images, %")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.005, "Test split. Risk-coverage curves; the ranking uses the uncertainty named in the legend. A curve closer to the bottom left is better.", fontsize=7.2)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage4_figure15.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default=None)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tables_only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out or a.stage4); out.mkdir(parents=True, exist_ok=True)
    if a.tables_only:
        cd, dd = pd.read_csv(out / "stage4_table16_cells.csv"), pd.read_csv(out / "stage4_table16_delta.csv")
        units, test = build_units(load_split(a.stage4, "val"), load_split(a.stage4, "test")), load_split(a.stage4, "test")
    else:
        cd, dd, units, test = analyse(a, out)
    tables(cd, dd, out); figure14(units, test, out); figure15(units, test, out)
    print("\nError-detection AUROC / AURC (x100) / low-quality detection AUROC, all test images")
    for c in COMBOS:
        g = lambda s: get(cd, c, "all", s)
        print(f"  {METHOD_LABEL[c[0]]:26s} {SCORE_LABEL[c[1]]:19s} {g('err_auroc')['estimate']:.3f} ({g('err_auroc')['ci_lo']:.3f}, {g('err_auroc')['ci_hi']:.3f})  "
              f"{g('aurc')['estimate'] * 100:.2f} ({g('aurc')['ci_lo'] * 100:.2f}, {g('aurc')['ci_hi'] * 100:.2f})  "
              f"{g('lowq_auroc')['estimate']:.3f} ({g('lowq_auroc')['ci_lo']:.3f}, {g('lowq_auroc')['ci_hi']:.3f})")
    print("\nChange from single-model entropy (paired; Holm over 6)")
    for _, r in dd.iterrows():
        print(f"  {METHOD_LABEL[r['method']]:26s} {SCORE_LABEL[r['score']]:19s} {r['stat']:10s} {r['delta']:+.4f} ({r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}) p_Holm {r['p_holm']:.3f}{STAR if r['p_holm'] < 0.05 else ''}")
    print("\nBy quality group (mean uncertainty, error rate)")
    for c in [("single", "total"), ("ensemble", "total"), ("ensemble", "epi")]:
        for g in GROUPS:
            e, m = get(cd, c, g, "err_rate")["estimate"], get(cd, c, g, "mean_unc")["estimate"]
            print(f"  {METHOD_LABEL[c[0]]:26s} {SCORE_LABEL[c[1]]:19s} {g:13s} error rate {e * 100:5.2f}%  mean uncertainty {m:.4f}")
        r = get(cd, c, "ratio low:high", "mean_unc"); print(f"  {'':46s} low:high ratio {r['estimate']:.2f} ({r['ci_lo']:.2f}, {r['ci_hi']:.2f})")
    print("\nsaved tables, csv files and figures 14 and 15 in", out)


if __name__ == "__main__":
    main()
