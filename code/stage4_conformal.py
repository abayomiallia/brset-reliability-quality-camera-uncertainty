"""stage4_conformal.py - Stage 4, H7b: split conformal prediction, marginal vs class-conditional vs Mondrian (quality x class). Table 20, Figure 18.

Model: the 5-seed deep ensemble of the Stage 3 winner; p = mean of the 5 sigmoid outputs (no recalibration is needed for conformal validity).
Nonconformity score of an image with true class k: s = 1 - p_k  (p_1 = p, p_0 = 1 - p).
Calibration set: the VALIDATION split. Evaluation: the TEST split. alpha = 0.05 and 0.10 (registered); Figure 18 uses a grid of alpha (exploratory).
Quantile for n calibration scores: q = the ceil((n + 1)(1 - alpha))/n empirical quantile ("higher"); if that level exceeds 1 the quantile is infinite
(every class is included). A class k enters the prediction set of a test image if 1 - p_k <= q.
Methods
  marginal           one q from all validation images.
  class_conditional  one q per true class (positive, negative).
  mondrian           one q per (quality group x true class) stratum. REGISTERED FALLBACK: a stratum with fewer than --min_n (30) calibration images uses the
                     marginal q. Every fallback is reported (stage4_conformal_quantiles.csv). With the real split the low-quality positive stratum has 13
                     validation images, so it always falls back.
Exploratory sensitivity variants of the Mondrian method (csv only, not in Table 20):
  mondrian_fb_class   same rule, but fallback to the class-conditional q instead of the marginal q;
  mondrian_finite     fallback only when the stratum is too small for a finite quantile (n < ceil(1/alpha) - 1, i.e. 19 at 0.05 and 9 at 0.10), else the stratum q.
The test-image quality group is known at test time (the quality flag); the stratum of a hypothesised label k is (quality group, k).
Coverage = share of test images whose true class is in the set. Reported overall, by true class, by quality group and by quality x class; also mean set
size and share of singleton sets. 95% CIs: patient-level cluster bootstrap on the TEST split (2,000 replicates); the calibration quantiles are held fixed, so
the intervals reflect test sampling only, not variation of the calibration set. Paired differences from marginal conformal sets use the same resample, with
bootstrap p and Holm over the 2 comparisons within each alpha and group. Cells with fewer than 30 test positives are descriptive (estimate only, dagger).

    !"{sys.executable}" stage4_conformal.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4
Writes stage4_table20_cells.csv, stage4_table20_delta.csv, stage4_conformal_quantiles.csv, stage4_figure18_grid.csv, stage4_figure18.png/pdf, paper/table20_paper.*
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

import metrics as M
from paper_tables import DAG, STAR, T, cell, write
from stage4_lib import load_split, patient_groups, pct, pval

ALPHAS = [0.10, 0.05]
GRID = np.round(np.arange(0.01, 0.301, 0.01), 2)
METHODS = ["marginal", "class_conditional", "mondrian", "mondrian_fb_class", "mondrian_finite"]
TABLE_METHODS = ["marginal", "class_conditional", "mondrian"]
LAB = {"marginal": "Marginal", "class_conditional": "Class-conditional", "mondrian": "Mondrian (quality x class)",
       "mondrian_fb_class": "Mondrian, fallback to class-conditional (exploratory)", "mondrian_finite": "Mondrian, minimum for a finite quantile (exploratory)"}
GROUPS = ["all", "positives", "negatives", "high quality", "low quality", "high_pos", "high_neg", "low_pos", "low_neg"]
TGROUPS = ["all", "positives", "negatives", "high quality", "low quality", "low_pos"]
GLAB = {"all": "All images", "positives": "Positives", "negatives": "Negatives", "high quality": "High quality", "low quality": "Low quality",
        "high_pos": "High-quality positives", "high_neg": "High-quality negatives", "low_pos": "Low-quality positives", "low_neg": "Low-quality negatives"}
STATS = ["coverage", "size", "singleton", "empty"]
MCOL = {"marginal": "#6B6B6B", "class_conditional": "#0072B2", "mondrian": "#D55E00"}


def quantile(scores, alpha):
    n = len(scores)
    if n == 0:
        return np.inf
    lev = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if lev > 1 else float(np.quantile(scores, lev, method="higher"))


def build_q(pv, yv, lv, alpha, min_n):
    """-> dict method -> q array [quality group 0/1, class 0/1], plus rows describing the strata"""
    sc = np.where(yv == 1, 1 - pv, pv)
    qm = quantile(sc, alpha)
    qc = [quantile(sc[yv == k], alpha) for k in (0, 1)]
    Q = {"marginal": np.full((2, 2), qm), "class_conditional": np.array([qc, qc])}
    fin = int(np.ceil(1 / alpha)) - 1
    prim, fbc, fin_q = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))
    rows = []
    for g in (0, 1):
        for k in (0, 1):
            m = (lv == g) & (yv == k); n = int(m.sum()); qs = quantile(sc[m], alpha)
            prim[g, k] = qs if n >= min_n else qm
            fbc[g, k] = qs if n >= min_n else qc[k]
            fin_q[g, k] = qs if n >= fin else qm
            rows.append(dict(alpha=alpha, quality="low" if g else "high", true_class=k, n_cal=n, q_stratum=qs, q_marginal=qm, q_class=qc[k],
                             mondrian_uses_marginal=bool(n < min_n), finite_variant_uses_marginal=bool(n < fin), min_n=min_n, finite_min=fin))
    Q.update(mondrian=prim, mondrian_fb_class=fbc, mondrian_finite=fin_q)
    return Q, rows


def sets(pt, lt, Q):
    """inclusion matrix [N, 2]: class k is in the set if 1 - p_k <= q[quality, k]"""
    s0 = (pt <= Q[lt, 0]); s1 = ((1 - pt) <= Q[lt, 1])        # 1 - p_0 = p ; 1 - p_1 = 1 - p
    return np.stack([s0, s1], 1)


def stat_matrix(pt, yt, lt, Qs):
    """rows ordered (method, alpha-key, stat)"""
    rows, keys = [], []
    for key, Q in Qs:
        for m in METHODS:
            if m not in Q:
                continue
            S = sets(pt, lt, Q[m])
            size = S.sum(1)
            rows += [S[np.arange(len(yt)), yt].astype(float), size.astype(float), (size == 1).astype(float), (size == 0).astype(float)]
            keys += [(m, key, "coverage"), (m, key, "size"), (m, key, "singleton"), (m, key, "empty")]
    return np.array(rows), keys


def boot_means(X, masks, W):
    """X [K, N]; masks [G, N] bool; W [B, N] resample counts -> point [K, G], reps [B, K, G]"""
    G = len(masks)
    point = np.array([X[:, m].mean(1) if m.any() else np.full(len(X), np.nan) for m in masks]).T
    reps = np.zeros((len(W), len(X), G))
    for gi, m in enumerate(masks):
        Wm = W * m[None, :]
        den = Wm.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps[:, :, gi] = (Wm @ X.T) / den[:, None]
    return point, reps


def resample_counts(patient_id, n_boot, seed):
    byp = patient_groups(patient_id)
    rng = np.random.default_rng(seed)
    N = len(patient_id)
    W = np.zeros((n_boot, N), dtype=np.float32)
    for b in range(n_boot):
        for i in rng.integers(0, len(byp), len(byp)):
            W[b, byp[i]] += 1
    return W


def analyse(a, out):
    val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test")
    pv, pt = expit(val["det_logit"]).mean(0), expit(test["det_logit"]).mean(0)
    yv, yt = val["y"].astype(int), test["y"].astype(int)
    lv, lt = val["low_quality"].astype(int), test["low_quality"].astype(int)
    print(f"calibration (validation): {len(yv)} images, {int(yv.sum())} positives, low quality {int(lv.sum())} images, {int(yv[lv == 1].sum())} positives")
    print(f"evaluation (test): {len(yt)} images, {int(yt.sum())} positives, low quality {int(lt.sum())} images, {int(yt[lt == 1].sum())} positives")
    masks = np.array([np.ones(len(yt), bool), yt == 1, yt == 0, lt == 0, lt == 1, (lt == 0) & (yt == 1), (lt == 0) & (yt == 0), (lt == 1) & (yt == 1), (lt == 1) & (yt == 0)])
    Qs, qrows = [], []
    for al in ALPHAS:
        Q, r = build_q(pv, yv, lv, al, a.min_n); Qs.append((al, Q)); qrows += r
    qd = pd.DataFrame(qrows); qd.to_csv(out / "stage4_conformal_quantiles.csv", index=False)
    print("\ncalibration strata and fallbacks (Mondrian uses the marginal quantile when n_cal < %d):" % a.min_n)
    print(qd.round(4).to_string(index=False))
    X, keys = stat_matrix(pt, yt, lt, Qs)
    W = resample_counts(test["patient_id"], a.n_boot, a.seed)
    point, reps = boot_means(X, masks, W)
    cells = []
    for k, (m, al, st) in enumerate(keys):
        for gi, g in enumerate(GROUPS):
            lo, hi = pct(reps[:, k, gi])
            cells.append(dict(method=m, alpha=al, stat=st, group=g, estimate=point[k, gi], ci_lo=lo, ci_hi=hi,
                              n_img=int(masks[gi].sum()), n_pos=int(yt[masks[gi]].sum())))
    kidx = {key: i for i, key in enumerate(keys)}
    # under-coverage gap = target (1 - alpha) minus observed coverage, in coverage units: positive = under-coverage, negative = over-coverage
    cellidx = [GROUPS.index(g) for g in ("high_pos", "high_neg", "low_pos", "low_neg")]
    for m in METHODS:
        for al in ALPHAS:
            k = kidx[(m, al, "coverage")]
            for gi, g in enumerate(GROUPS):
                lo, hi = pct((1 - al) - reps[:, k, gi])
                cells.append(dict(method=m, alpha=al, stat="gap", group=g, estimate=(1 - al) - point[k, gi], ci_lo=lo, ci_hi=hi,
                                  n_img=int(masks[gi].sum()), n_pos=int(yt[masks[gi]].sum())))
            wr = np.nanmax((1 - al) - reps[:, k][:, cellidx], axis=1)
            lo, hi = pct(wr)
            cells.append(dict(method=m, alpha=al, stat="gap", group="worst quality x class cell", estimate=float(np.nanmax((1 - al) - point[k, cellidx])),
                              ci_lo=lo, ci_hi=hi, n_img=int(masks[cellidx].sum()), n_pos=int(yt[masks[cellidx[0]] | masks[cellidx[2]]].sum())))
    cd = pd.DataFrame(cells)
    deltas = []
    for al in ALPHAS:
        for st in ("coverage", "size"):
            for gi, g in enumerate(GROUPS):
                rows = []
                for m in ("class_conditional", "mondrian"):
                    d = reps[:, kidx[(m, al, st)], gi] - reps[:, kidx[("marginal", al, st)], gi]
                    lo, hi = pct(d)
                    rows.append(dict(method=m, alpha=al, stat=st, group=g, delta=point[kidx[(m, al, st)], gi] - point[kidx[("marginal", al, st)], gi],
                                     ci_lo=lo, ci_hi=hi, p_raw=pval(d), n_pos=int(yt[masks[gi]].sum())))
                for r, q in zip(rows, M.holm([r["p_raw"] for r in rows])):
                    r["p_holm"] = float(q); deltas.append(r)
    dd = pd.DataFrame(deltas)
    cd.to_csv(out / "stage4_table20_cells.csv", index=False); dd.to_csv(out / "stage4_table20_delta.csv", index=False)
    # Figure 18 grid: coverage vs alpha for marginal, class-conditional, Mondrian
    gq = [(al, build_q(pv, yv, lv, float(al), a.min_n)[0]) for al in GRID]
    Xg, kg = [], []
    for al, Q in gq:
        for m in TABLE_METHODS:
            S = sets(pt, lt, Q[m]); Xg.append(S[np.arange(len(yt)), yt].astype(float)); kg.append((m, float(al)))
    pg, rg = boot_means(np.array(Xg), masks, W)
    grid = []
    for k, (m, al) in enumerate(kg):
        for gi, g in enumerate(GROUPS):
            lo, hi = pct(rg[:, k, gi])
            grid.append(dict(method=m, alpha=al, group=g, coverage=pg[k, gi], ci_lo=lo, ci_hi=hi, n_pos=int(yt[masks[gi]].sum())))
    gd = pd.DataFrame(grid); gd.to_csv(out / "stage4_figure18_grid.csv", index=False)
    return cd, dd, gd


def tables(cd, dd, out):
    (out / "paper").mkdir(parents=True, exist_ok=True)
    n = cd.drop_duplicates("group").set_index("group")
    head = ["Method"] + [f"{GLAB[g]} ({int(n.loc[g, 'n_img']):,} images, {int(n.loc[g, 'n_pos'])} positives)" for g in TGROUPS]
    notes = ["Test split, referable diabetic retinopathy, 5-seed deep ensemble of EfficientNet-B3 with green-channel input. Split conformal prediction calibrated on the validation split "
             "(score 1 minus the probability of the true class). Coverage is the share of images whose true class is in the prediction set; the target is 90% at alpha = 0.10 and 95% at alpha = 0.05. "
             "95% patient-level cluster-bootstrap CIs on the test split; the calibration quantiles are fixed, so the CIs ignore variation of the calibration set. "
             "Mondrian: one quantile per quality x class stratum, with the marginal quantile used for strata with fewer than 30 calibration images (see the next note).",
             f"{DAG} Fewer than 30 positive images in the group: the estimate is descriptive and no confidence interval is given. "
             "The low-quality positive stratum has 13 validation images, so Mondrian prediction sets use the marginal quantile there and cannot be expected to restore its coverage. "
             f"{STAR} Holm-adjusted p < 0.05 for the paired difference from marginal conformal sets (2 comparisons within each alpha and group)."]
    t = T("table20_paper", "Table 20. Conformal prediction: coverage and set size by class and image-quality group.", head, [5.0] + [3.3] * 6, notes)
    t.nlabel = 1
    c = lambda m, al, st, g: cd[(cd["method"] == m) & np.isclose(cd["alpha"], al) & (cd["stat"] == st) & (cd["group"] == g)].iloc[0]
    d = lambda m, al, st, g: dd[(dd["method"] == m) & np.isclose(dd["alpha"], al) & (dd["stat"] == st) & (dd["group"] == g)].iloc[0]
    L = "ABCDEFGHIJ"; li = 0
    for al in ALPHAS:
        t.panel(f"{L[li]}. Coverage, %, alpha = {al:.2f} (target {100 * (1 - al):.0f}%)"); li += 1
        for m in TABLE_METHODS:
            r = [LAB[m]]
            for g in TGROUPS:
                x = c(m, al, "coverage", g)
                r.append(cell(x["estimate"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, 1, desc=x["n_pos"] < 30 and g in ("low_pos",)))
            t.add(*r)
    for al in ALPHAS:
        t.panel(f"{L[li]}. Change in coverage from marginal sets, percentage points, alpha = {al:.2f}"); li += 1
        for m in ("class_conditional", "mondrian"):
            r = [LAB[m]]
            for g in TGROUPS:
                x = d(m, al, "coverage", g)
                r.append(cell(x["delta"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, 1, desc=(g == "low_pos"), mark=STAR if x["p_holm"] < 0.05 and g != "low_pos" else ""))
            t.add(*r)
    for al in ALPHAS:
        t.panel(f"{L[li]}. Mean prediction-set size (classes per image), alpha = {al:.2f}"); li += 1
        for m in TABLE_METHODS:
            r = [LAB[m]]
            for g in TGROUPS:
                x = c(m, al, "size", g)
                r.append(cell(x["estimate"], x["ci_lo"], x["ci_hi"], 2, desc=(g == "low_pos")))
            t.add(*r)
    for al in ALPHAS:
        t.panel(f"{L[li]}. Share of empty prediction sets, %, alpha = {al:.2f}"); li += 1
        for m in TABLE_METHODS:
            r = [LAB[m]]
            for g in TGROUPS:
                x = c(m, al, "empty", g)
                r.append(cell(x["estimate"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, 1, desc=(g == "low_pos")))
            t.add(*r)
    for al in ALPHAS:
        t.panel(f"{L[li]}. Under-coverage gap, percentage points (target {100 * (1 - al):.0f}% minus observed coverage; positive = under-coverage), alpha = {al:.2f}"); li += 1
        for m in TABLE_METHODS:
            r = [LAB[m]]
            for g in TGROUPS:
                x = c(m, al, "gap", g)
                r.append(cell(x["estimate"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, 1, desc=(g == "low_pos")))
            t.add(*r)
    write(t, out / "paper")


def figure18(gd, out):
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    for A, g in zip(ax.ravel(), TGROUPS):
        A.plot([0.7, 1.0], [0.7, 1.0], color="0.55", ls="--", lw=1)
        for m in TABLE_METHODS:
            s = gd[(gd["method"] == m) & (gd["group"] == g)].sort_values("alpha")
            x = 1 - s["alpha"].values
            A.plot(x, s["coverage"], color=MCOL[m], lw=1.6, label=LAB[m])
            if g != "low_pos":
                A.fill_between(x, s["ci_lo"], s["ci_hi"], color=MCOL[m], alpha=0.12, lw=0)
        npos = int(gd[gd["group"] == g]["n_pos"].iloc[0])
        A.set_title(GLAB[g] + (f" ({npos} positives, no CI)" if g == "low_pos" else ""), fontsize=9)
        A.grid(color="0.92")
        for sp in ("top", "right"):
            A.spines[sp].set_visible(False)
        A.axvline(0.90, color="0.85", lw=0.8); A.axvline(0.95, color="0.85", lw=0.8)
    for A in ax[1]:
        A.set_xlabel("Target coverage, 1 - alpha")
    for A in ax[:, 0]:
        A.set_ylabel("Observed test coverage")
    ax[0, 0].set_xlim(0.69, 1.005); ax[0, 0].set_ylim(0.0, 1.02)
    ax[0, 0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.text(0.01, 0.005, "Test split. Calibration on the validation split. Dashed line: observed = target. Vertical lines: the registered alpha = 0.10 and 0.05. Bands: 95% patient-level bootstrap CIs\n"
             "(calibration quantiles fixed). Mondrian uses the marginal quantile for strata with fewer than 30 calibration images (always the low-quality positives). The alpha grid is exploratory.", fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage4_figure18.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def report(cd, dd):
    c = lambda m, al, st, g: cd[(cd["method"] == m) & np.isclose(cd["alpha"], al) & (cd["stat"] == st) & (cd["group"] == g)].iloc[0]
    for al in ALPHAS:
        print(f"\nCoverage % (95% CI), alpha = {al:.2f}, target {100 * (1 - al):.0f}%")
        print(f"  {'method':58s}" + "".join(f"{GLAB[g][:20]:>26s}" for g in GROUPS))
        for m in METHODS:
            line = f"  {LAB[m]:58s}"
            for g in GROUPS:
                x = c(m, al, "coverage", g)
                line += f"{x['estimate'] * 100:8.1f} ({x['ci_lo'] * 100:5.1f},{x['ci_hi'] * 100:5.1f})  "
            print(line)
        print(f"Mean set size / singleton share % / empty-set share %, alpha = {al:.2f}")
        for m in METHODS:
            line = f"  {LAB[m]:58s}"
            for g in ("all", "high quality", "low quality"):
                s, sg, em = c(m, al, "size", g), c(m, al, "singleton", g), c(m, al, "empty", g)
                line += f"  {g[:4]}: {s['estimate']:.3f} / {sg['estimate'] * 100:5.1f} / {em['estimate'] * 100:5.1f}"
            print(line)
        print(f"Under-coverage gap, percentage points (target minus coverage), alpha = {al:.2f}: all images / worst of the 4 quality x class cells")
        for m in METHODS:
            ga, gw = c(m, al, "gap", "all"), c(m, al, "gap", "worst quality x class cell")
            print(f"  {LAB[m]:58s} {ga['estimate'] * 100:+6.1f} ({ga['ci_lo'] * 100:+6.1f}, {ga['ci_hi'] * 100:+6.1f})   worst {gw['estimate'] * 100:+6.1f} ({gw['ci_lo'] * 100:+6.1f}, {gw['ci_hi'] * 100:+6.1f})")
    print("\nChange in coverage from marginal (percentage points; Holm over 2 within alpha and group)")
    s = dd[(dd["stat"] == "coverage") & dd["group"].isin(TGROUPS)]
    for _, r in s.iterrows():
        print(f"  alpha {r['alpha']:.2f} {LAB[r['method']][:20]:20s} {GLAB[r['group']]:22s} {r['delta'] * 100:+6.1f} ({r['ci_lo'] * 100:+6.1f}, {r['ci_hi'] * 100:+6.1f}) p_Holm {r['p_holm']:.3f}{STAR if r['p_holm'] < 0.05 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default=None)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_n", type=int, default=30, help="minimum calibration images per Mondrian stratum (registered rule: fall back to marginal)")
    ap.add_argument("--tables_only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out or a.stage4); out.mkdir(parents=True, exist_ok=True)
    if a.tables_only:
        cd, dd, gd = (pd.read_csv(out / f) for f in ("stage4_table20_cells.csv", "stage4_table20_delta.csv", "stage4_figure18_grid.csv"))
    else:
        cd, dd, gd = analyse(a, out)
    tables(cd, dd, out); figure18(gd, out); report(cd, dd)
    print("\nsaved Table 20 files, stage4_figure18 and csv files in", out)


if __name__ == "__main__":
    main()
