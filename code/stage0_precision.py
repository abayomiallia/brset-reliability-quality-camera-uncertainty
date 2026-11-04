"""stage0_precision.py - E0.3 precision check: how wide are the confidence intervals in the small test strata?

Part A (empirical): uses the saved Stage 1 test predictions of referable-DR runs (default ResNet-50, 5 seeds) and
the validation-fixed 90%-sensitivity threshold. Patient-level bootstrap of the whole test set (same design as
Table 3); in each replicate the metrics of every stratum are computed for each seed and averaged over seeds.
Reported per stratum: positives, negatives, AUROC and sensitivity with 95% percentile CI and half-width,
exact (Clopper-Pearson) CI for sensitivity, and the share of replicates in which the stratum had to be skipped
(no positives or no negatives).
Part B (planning): expected half-width of the sensitivity CI (exact) and of the AUROC CI (Hanley-McNeil) as a
function of the number of positives, to show how many positives a stratum would need.

    !"{sys.executable}" stage0_precision.py --runs C:/brset_runs --out C:/brset_runs/stage0
    (--n_boot 200 for a quick test; --models resnet50 densenet121 ... to add architectures)
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

import metrics as M

TAGS = {"resnet50": "resnet50", "densenet121": "densenet121", "efficientnet_b3": "efficientnet_b3",
        "vit": "vit_base_patch16_224"}


def cp(k, n, a=0.05):
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def hanley_se(auc, n1, n0):
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0))


def strata(df):
    cam = df.camera_name.astype(str).str.strip().str.replace("NIKON", "Nikon", regex=False)
    lq = df.low_quality.values == 1
    out = {"all": np.ones(len(df), bool), "high quality": ~lq, "low quality": lq}
    for c in sorted(cam.unique()):
        out[c] = (cam == c).values
        out[f"{c}, high quality"] = (cam == c).values & ~lq
        out[f"{c}, low quality"] = (cam == c).values & lq
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="stage0")
    ap.add_argument("--models", nargs="+", default=["resnet50"], choices=list(TAGS))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []

    for mname in a.models:
        runs_m = []
        for s in range(5):
            d = runs / f"dr_{TAGS[mname]}_rgb_s{s}"
            te = pd.read_csv(d / "preds_test.csv")
            thr = json.load(open(d / "thr.json"))["sens90"]
            runs_m.append((te, thr))
        te0 = runs_m[0][0]
        masks = strata(te0)
        y = te0["y_0"].values.astype(int)
        P = [M.sigmoid(te["logit_0"].values) for te, _ in runs_m]
        T = [thr for _, thr in runs_m]
        by_pat = list(te0.groupby("patient_id").indices.values())
        names = list(masks)
        point = {}
        for nm, m in masks.items():
            pos, neg = int((y[m] == 1).sum()), int((y[m] == 0).sum())
            auc = [roc_auc_score(y[m], p[m]) if pos and neg else np.nan for p in P]
            sens = [((p[m] >= t) & (y[m] == 1)).sum() / pos if pos else np.nan for p, t in zip(P, T)]
            k = int(round(np.nanmean(sens) * pos)) if pos else 0
            point[nm] = dict(pos=pos, neg=neg, auroc=np.nanmean(auc), sens=np.nanmean(sens), k=k)
        rep_auc = {nm: [] for nm in names}
        rep_sen = {nm: [] for nm in names}
        skipped = {nm: 0 for nm in names}
        for b in range(a.n_boot):
            idx = np.concatenate([by_pat[i] for i in rng.integers(0, len(by_pat), len(by_pat))])
            yb = y[idx]
            for nm, m in masks.items():
                mb = m[idx]
                ys = yb[mb]
                pos, neg = int(ys.sum()), int((1 - ys).sum())
                if pos == 0 or neg == 0:
                    skipped[nm] += 1
                    continue
                aucs, sens = [], []
                for p, t in zip(P, T):
                    ps = p[idx][mb]
                    aucs.append(roc_auc_score(ys, ps))
                    sens.append(((ps >= t) & (ys == 1)).sum() / pos)
                rep_auc[nm].append(np.mean(aucs)); rep_sen[nm].append(np.mean(sens))
            if (b + 1) % 200 == 0:
                print(f"  {mname}: bootstrap {b + 1}/{a.n_boot}", flush=True)
        for nm in names:
            pt = point[nm]
            alo, ahi = np.percentile(rep_auc[nm], [2.5, 97.5]) if rep_auc[nm] else (np.nan, np.nan)
            slo, shi = np.percentile(rep_sen[nm], [2.5, 97.5]) if rep_sen[nm] else (np.nan, np.nan)
            clo, chi = cp(pt["k"], pt["pos"])
            rows.append({"model": mname, "stratum": nm, "images": int(masks[nm].sum()), "positives": pt["pos"],
                         "negatives": pt["neg"], "AUROC": pt["auroc"], "AUROC_lo": alo, "AUROC_hi": ahi,
                         "AUROC_halfwidth": (ahi - alo) / 2, "sens": pt["sens"], "sens_lo": slo, "sens_hi": shi,
                         "sens_halfwidth": (shi - slo) / 2, "sens_exact_lo": clo, "sens_exact_hi": chi,
                         "sens_exact_halfwidth": (chi - clo) / 2, "pct_replicates_skipped": 100 * skipped[nm] / a.n_boot})
    res = pd.DataFrame(rows)
    res.to_csv(out / "e03_precision_empirical.csv", index=False)
    show = res[["model", "stratum", "images", "positives", "negatives", "AUROC", "AUROC_halfwidth", "sens",
                "sens_halfwidth", "sens_exact_halfwidth", "pct_replicates_skipped"]].round(3)
    print("\nPart A. Test-set strata (half-width = half the 95% CI width)")
    print(show.to_string(index=False))

    # ---- Part B: planning table
    plan = []
    n_neg_ratio = 10                                           # about 10 negatives per positive in a stratum
    for npos in (10, 13, 20, 26, 30, 50, 75, 100, 150, 200):
        k = int(round(0.85 * npos))
        lo, hi = cp(k, npos)
        for auc in (0.95,):
            se = hanley_se(auc, npos, npos * n_neg_ratio)
            plan.append({"positives": npos, "sens_halfwidth_exact (true sens 0.85)": (hi - lo) / 2,
                         "AUROC_halfwidth_HM (true AUROC 0.95, 10 neg per pos)": 1.96 * se})
    plan = pd.DataFrame(plan)
    plan.to_csv(out / "e03_precision_planning.csv", index=False)
    print("\nPart B. Expected half-widths as a function of the number of positives")
    print(plan.round(3).to_string(index=False))
    print("\nsaved e03_precision_empirical.csv and e03_precision_planning.csv in", out)


if __name__ == "__main__":
    main()
