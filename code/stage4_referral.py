"""stage4_referral.py - Stage 4, H6b: referral policies. Table 18 and Figure 16.

Test split, referable DR, EfficientNet-B3 + green channel. Cases are referred to a human reader; the rest are decided automatically at the
model's validation-fixed 90%-sensitivity threshold. Three policies refer the top x% of the test images by a key:
  uncertainty only : most uncertain first (the score named below);
  quality gate only: every low-quality image first (random order among them), then the remaining budget at random among high-quality images
                     (so that all policies are compared at the SAME referral rate; averaged over 10 random orders);
  combined         : low-quality images first, ordered by uncertainty, then the high-quality images ordered by uncertainty.
Referral levels registered: 0, 5, 10, 15, 20 and 30%; curves use every 1% from 0 to 30%. The low-quality share of the test set is shown in
the figure; below that share the quality gate refers only low-quality images, and the combined policy refers the most uncertain of them.
Primary score (fixed before looking at results): deep-ensemble predictive entropy. Secondary scores in the csv files: single-model entropy
(mean over 5 seeds) and ensemble mutual information.
Reported on the retained (automatically decided) images: sensitivity (H6b), specificity, error rate; also the share of all positives referred
and the share of low-quality images referred. CIs: patient-level cluster bootstrap (2,000 replicates; the policy is re-applied inside every
replicate; same resample for every policy and score). H6b: combined minus uncertainty-only retained sensitivity, paired, bootstrap p
(two-sided), Holm over the 5 non-zero referral levels within each comparison.

    !"{sys.executable}" stage4_referral.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4
Writes stage4_table18_cells.csv, stage4_table18_delta.csv, stage4_figure16_curves.csv, stage4_figure16.png/pdf, paper/table18_paper.*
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

import metrics as M
from paper_tables import STAR, T, cell, write
from stage4_lib import build_units, errors, load_split, pct, pval, resamples, units_of

POLICIES = ["uncertainty", "quality_gate", "combined"]
PLAB = {"uncertainty": "Uncertainty only", "quality_gate": "Quality gate only", "combined": "Quality gate + uncertainty"}
PCOL = {"uncertainty": "#0072B2", "quality_gate": "#E69F00", "combined": "#009E73"}
SCORERS = [("ensemble", "total"), ("single", "total"), ("ensemble", "epi")]
SLAB = {("ensemble", "total"): "ensemble predictive entropy (primary)", ("single", "total"): "single-model entropy",
        ("ensemble", "epi"): "ensemble mutual information"}
STATS = ["sens", "spec", "err_rate", "pos_referred", "low_referred", "sys_sens"]
FR = np.round(np.arange(0, 31) * 0.01, 2)
REG = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
D = 10


def orders(unc, low, rnd):
    """referral order (first = referred first) of the three policies"""
    return {"uncertainty": np.argsort(-unc, kind="stable"),
            "combined": np.lexsort((-unc, -low)),
            "quality_gate": [np.lexsort((r, -low)) for r in rnd]}


def curve(o, pred, y, low):
    """statistics of the retained images after referring the first k of order o, for every k in FR -> [len(FR), len(STATS)]"""
    n = len(o); k = np.round(FR * n).astype(int)
    z = lambda v: np.concatenate([[0], np.cumsum(v[o])])
    cpos, cneg, clow, cerr, ctp, ctn = z(y), z(1 - y), z(low), z(pred != y), z((pred == 1) & (y == 1)), z((pred == 0) & (y == 0))
    cfn = z((pred == 0) & (y == 1))
    P, N, L, E, TP, TN, FN = cpos[-1], cneg[-1], clow[-1], cerr[-1], ctp[-1], ctn[-1], cfn[-1]
    with np.errstate(all="ignore"):
        out = np.stack([(TP - ctp[k]) / (P - cpos[k]), (TN - ctn[k]) / (N - cneg[k]), (E - cerr[k]) / (n - k),
                        cpos[k] / P, clow[k] / L, 1 - (FN - cfn[k]) / P], 1)
    return out


def unit_curves(u, score, y, low, idx, rnd):
    pred = (u["p"][idx] >= u["thr"]).astype(int); yy, ll = y[idx], low[idx]
    o = orders(u[score][idx], ll, [r[idx] for r in rnd])
    return {"uncertainty": curve(o["uncertainty"], pred, yy, ll), "combined": curve(o["combined"], pred, yy, ll),
            "quality_gate": np.mean([curve(q, pred, yy, ll) for q in o["quality_gate"]], 0)}


def scorer_curves(units, sc, y, low, idx, rnd):
    res = [unit_curves(u, sc[1], y, low, idx, rnd) for u in units_of(units, sc[0])]
    return np.stack([np.nanmean([r[p] for r in res], 0) for p in POLICIES])          # [policy, FR, stats]


def analyse(a, out):
    val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test")
    units = build_units(val, test)
    y, low = test["y"].astype(int), test["low_quality"].astype(int)
    rnd = np.random.default_rng(a.seed + 99).random((D, len(y)))
    print(f"test: {len(y)} images, {int(y.sum())} positives, {int(low.sum())} low quality ({low.mean():.1%})")
    point = np.stack([scorer_curves(units, sc, y, low, np.arange(len(y)), rnd) for sc in SCORERS])      # [scorer, policy, FR, stats]
    rep = np.zeros((a.n_boot,) + point.shape)
    for b, idx in enumerate(resamples(test["patient_id"], a.n_boot, a.seed)):
        for si, sc in enumerate(SCORERS):
            rep[b, si] = scorer_curves(units, sc, y, low, idx, rnd)
        if (b + 1) % 250 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)
    cells, curves_, deltas = [], [], []
    for si, sc in enumerate(SCORERS):
        for pi, p in enumerate(POLICIES):
            for fi, f in enumerate(FR):
                for ti, s in enumerate(STATS):
                    v = rep[:, si, pi, fi, ti]
                    lo, hi = pct(v) if np.isfinite(v).any() else (np.nan, np.nan)
                    row = dict(scorer=f"{sc[0]}:{sc[1]}", policy=p, fraction=f, stat=s, estimate=point[si, pi, fi, ti], ci_lo=lo, ci_hi=hi)
                    curves_.append(row)
                    if f in REG:
                        cells.append(row)
        for comp in ("combined", "quality_gate"):
            rows = []
            for fi, f in enumerate(FR):
                if f not in REG or f == 0:
                    continue
                for ti, s in enumerate(("sens", "err_rate", "sys_sens")):
                    ti = STATS.index(s)
                    d = rep[:, si, POLICIES.index(comp), fi, ti] - rep[:, si, 0, fi, ti]
                    est = point[si, POLICIES.index(comp), fi, ti] - point[si, 0, fi, ti]
                    lo, hi = pct(d)
                    rows.append(dict(scorer=f"{sc[0]}:{sc[1]}", comparison=f"{comp} minus uncertainty", fraction=f, stat=s, delta=est,
                                     ci_lo=lo, ci_hi=hi, p_raw=pval(d)))
            for s in ("sens", "err_rate", "sys_sens"):
                sub = [r for r in rows if r["stat"] == s]
                for r, q in zip(sub, M.holm([r["p_raw"] for r in sub])):
                    r["p_holm"] = float(q)
            deltas += rows
    cd, dd, cv = pd.DataFrame(cells), pd.DataFrame(deltas), pd.DataFrame(curves_)
    cd.to_csv(out / "stage4_table18_cells.csv", index=False); dd.to_csv(out / "stage4_table18_delta.csv", index=False)
    cv.to_csv(out / "stage4_figure16_curves.csv", index=False)
    return cd, dd, cv, float(low.mean()), int(y.sum()), int(low.sum())


def tables(cd, dd, out, n_pos, n_low):
    (out / "paper").mkdir(parents=True, exist_ok=True)
    sc = "ensemble:total"
    notes = ["Test split, referable diabetic retinopathy, EfficientNet-B3 with green-channel input, 5-seed deep ensemble. The most uncertain x% of images (ensemble predictive entropy) "
             "are referred to a reader; the rest are decided at the validation-fixed 90%-sensitivity threshold. Values are for the images that remain automated. "
             f"Test set: {n_pos} positives, {n_low} low-quality images. Quality gate only: low-quality images first (random order), then random high-quality images so that "
             "every policy refers the same share of images (mean of 10 random orders). Combined: low-quality images first, ordered by uncertainty, then high-quality images by uncertainty. "
             "95% patient-level cluster-bootstrap CIs (2,000 replicates; the policy is re-applied in every replicate).",
             f"{STAR} Holm-adjusted p < 0.05 within the 5 non-zero referral levels of one comparison (paired difference from uncertainty only). "
             "H6b: combined versus uncertainty only for retained sensitivity."]
    t = T("table18_paper", "Table 18. Referral policies: performance on the images that remain automated.",
          ["Referred, %"] + [PLAB[p] for p in POLICIES], [3.0, 5.0, 5.0, 5.0], notes)
    t.nlabel = 1; t.portrait = True
    g = lambda p, f, s: cd[(cd["scorer"] == sc) & (cd["policy"] == p) & (np.isclose(cd["fraction"], f)) & (cd["stat"] == s)].iloc[0]
    for letter, title, s, nd in (("A", "Retained sensitivity, %", "sens", 1), ("B", "Retained specificity, %", "spec", 2),
                                 ("C", "Error rate among retained images, %", "err_rate", 2), ("D", "Share of all positives referred, %", "pos_referred", 1),
                                 ("F", "Exploratory: system sensitivity if referred cases are read correctly, %", "sys_sens", 1)):
        t.panel(f"{letter}. {title}")
        for f in REG:
            r = [f"{f * 100:.0f}"]
            for p in POLICIES:
                x = g(p, f, s)
                r.append(cell(x["estimate"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, nd))
            t.add(*r)
    t.panel("E. Change in retained sensitivity from uncertainty only, percentage points")
    d = lambda comp, f, s: dd[(dd["scorer"] == sc) & (dd["comparison"] == f"{comp} minus uncertainty") & (np.isclose(dd["fraction"], f)) & (dd["stat"] == s)].iloc[0]
    for f in REG[1:]:
        r = [f"{f * 100:.0f}", "reference"]
        for comp in ("quality_gate", "combined"):
            x = d(comp, f, "sens")
            r.append(cell(x["delta"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, 1, mark=STAR if x["p_holm"] < 0.05 else ""))
        t.add(*r)
    write(t, out / "paper")


def figure16(cv, out, low_share):
    sc = "ensemble:total"
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for A, (s, title, mult) in zip(ax, (("sens", "A. Sensitivity of the automated cases, %", 100), ("err_rate", "B. Error rate of the automated cases, %", 100),
                                        ("sys_sens", "C. System sensitivity, % (exploratory)", 100))):
        for p in POLICIES:
            x = cv[(cv["scorer"] == sc) & (cv["policy"] == p) & (cv["stat"] == s)].sort_values("fraction")
            A.plot(x["fraction"] * 100, x["estimate"] * mult, color=PCOL[p], lw=1.8, label=PLAB[p])
            A.fill_between(x["fraction"] * 100, x["ci_lo"] * mult, x["ci_hi"] * mult, color=PCOL[p], alpha=0.14, lw=0)
        A.axvline(low_share * 100, color="0.5", ls=":", lw=1)
        A.text(low_share * 100 + 0.3, A.get_ylim()[0], " low-quality\n share", fontsize=7.5, color="0.4", va="bottom")
        A.set_xlabel("Images referred, %"); A.set_ylabel(title, fontsize=8); A.grid(color="0.92")
        for sp in ("top", "right"):
            A.spines[sp].set_visible(False)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.07))
    fig.text(0.01, 0.005, "Test split. Lines: estimate; bands: 95% patient-level bootstrap CIs. The policy is re-applied in every bootstrap replicate. "
             "Quality gate only: low-quality images first, then random images. Panel C is exploratory: 1 minus (positives missed among the automated cases) / (all positives).", fontsize=7.2)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage4_figure16.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default=None)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tables_only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out or a.stage4); out.mkdir(parents=True, exist_ok=True)
    if a.tables_only:
        cd, dd, cv = (pd.read_csv(out / f) for f in ("stage4_table18_cells.csv", "stage4_table18_delta.csv", "stage4_figure16_curves.csv"))
        te = load_split(a.stage4, "test"); low_share, n_pos, n_low = float(te["low_quality"].mean()), int(te["y"].sum()), int(te["low_quality"].sum())
    else:
        cd, dd, cv, low_share, n_pos, n_low = analyse(a, out)
    tables(cd, dd, out, n_pos, n_low); figure16(cv, out, low_share)
    for scorer in dict.fromkeys(cd["scorer"]):
        print(f"\nRetained sensitivity %, referral score {scorer}")
        for f in REG:
            line = f"  {f * 100:3.0f}%  "
            for p in POLICIES:
                x = cd[(cd["scorer"] == scorer) & (cd["policy"] == p) & np.isclose(cd["fraction"], f) & (cd["stat"] == "sens")].iloc[0]
                line += f"{PLAB[p]}: {x['estimate'] * 100:5.1f} ({x['ci_lo'] * 100:5.1f}, {x['ci_hi'] * 100:5.1f})   "
            print(line)
        print("  exploratory system sensitivity % (referred cases assumed read correctly)")
        for f in REG:
            line = f"  {f * 100:3.0f}%  "
            for p in POLICIES:
                x = cd[(cd["scorer"] == scorer) & (cd["policy"] == p) & np.isclose(cd["fraction"], f) & (cd["stat"] == "sys_sens")].iloc[0]
                line += f"{PLAB[p]}: {x['estimate'] * 100:5.1f} ({x['ci_lo'] * 100:5.1f}, {x['ci_hi'] * 100:5.1f})   "
            print(line)
        print("  change from uncertainty only, percentage points (paired)")
        for _, r in dd[(dd["scorer"] == scorer) & (dd["stat"] == "sens")].iterrows():
            print(f"    {r['fraction'] * 100:3.0f}%  {r['comparison']:34s} {r['delta'] * 100:+5.1f} ({r['ci_lo'] * 100:+5.1f}, {r['ci_hi'] * 100:+5.1f}) p_Holm {r['p_holm']:.3f}{STAR if r['p_holm'] < 0.05 else ''}")
    print("\nsaved Table 18 files, stage4_figure16 and csv files in", out)


if __name__ == "__main__":
    main()
