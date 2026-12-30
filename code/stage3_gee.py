"""stage3_gee.py - Stage 3, E3.3: interaction tests (transform x quality, transform x camera) by logistic GEE.

Model (registration, Section 5), one per architecture:
    outcome  = 1 if the thresholded decision for the image is correct, 0 otherwise
               (threshold = per-seed validation-fixed 90%-sensitivity threshold; correct for positives AND negatives)
    unit     = one row per test image x input (rgb, clahe, green, vessel) x seed (3 seeds)
    terms    = intercept, transform (reference RGB), quality (reference high), camera (reference Canon) and all two-way
               interactions (transform x quality, transform x camera, quality x camera); 13 coefficients
    cluster  = patient; working correlation = exchangeable; robust (sandwich) standard errors, z tests
Holm correction is applied within each family of one architecture: the 3 transform x quality terms, and separately the
3 transform x camera terms. A joint Wald test of each family (3 df) is reported as an additional, exploratory result.

Reading the coefficients: log odds of a correct decision. A transform x quality coefficient is the difference between the
transform and RGB in the (low minus high quality) change of the log odds of a correct decision; negative = the transform loses
more on low-quality images than RGB does. The same holds for camera (Nikon minus Canon). Odds ratios are exp(coefficient).
Camera is a proxy for centre. The outcome is accuracy at one operating point, not AUROC, because AUROC is not defined per image
and the low-quality group has too few positives (about 13) for ranked metrics.

Needs statsmodels. Writes to --out:
    stage3_table13_gee.csv         every coefficient: estimate, robust SE, z, p, Holm p (family terms), odds ratio and CI
    stage3_table13_joint.csv       joint Wald tests of the two interaction families
    stage3_table13_accuracy.csv    descriptive accuracy per architecture x input x quality x camera

    !"{sys.executable}" stage3_gee.py --runs C:/brset_runs --out C:/brset_runs/stage2
    (--dry builds the data and prints the descriptive accuracies without fitting; use it first)
"""
from __future__ import annotations
import argparse, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

import metrics as M
from stage3_analyze import NAMES, PREPS, TRANSFORMS, load_cells

FAMILIES = {"transform x quality": [f"{t} x low quality" for t in TRANSFORMS],
            "transform x camera": [f"{t} x Nikon" for t in TRANSFORMS]}


def long_frame(ref, cells, tag):
    y = ref["y_0"].values.astype(int)
    low = ref["low_quality"].values.astype(int)
    cam = ref["camera_name"].astype(str).str.strip().str.split().str[0].str.capitalize().values
    assert set(cam) == {"Canon", "Nikon"}, f"unexpected cameras {set(cam)}"
    nik = (cam == "Nikon").astype(int)
    parts = []
    for prep in PREPS:
        P, T = cells[(tag, prep)]
        for si in range(len(P)):
            pred = P[si] >= T[si]
            parts.append(pd.DataFrame({"correct": (pred == (y == 1)).astype(int), "transform": prep, "seed": si,
                                       "low": low, "nikon": nik, "patient": ref["patient_id"].values}))
    return pd.concat(parts, ignore_index=True).sort_values("patient", kind="stable").reset_index(drop=True)


def design(d):
    X = pd.DataFrame({"intercept": 1.0}, index=d.index)
    for t in TRANSFORMS:
        X[t] = (d["transform"] == t).astype(float)
    X["low quality"] = d["low"].astype(float)
    X["Nikon"] = d["nikon"].astype(float)
    for t in TRANSFORMS:
        X[f"{t} x low quality"] = X[t] * X["low quality"]
    for t in TRANSFORMS:
        X[f"{t} x Nikon"] = X[t] * X["Nikon"]
    X["low quality x Nikon"] = X["low quality"] * X["Nikon"]
    return X


def accuracy_table(d, arch):
    g = d.groupby(["transform", "low", "nikon"]).correct.agg(["mean", "size"]).reset_index()
    g.insert(0, "architecture", arch)
    g["quality"] = np.where(g["low"] == 1, "low", "high"); g["camera"] = np.where(g["nikon"] == 1, "Nikon", "Canon")
    g["n_obs"] = g["size"]; g["accuracy"] = g["mean"]
    return g[["architecture", "transform", "quality", "camera", "n_obs", "accuracy"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=".")
    ap.add_argument("--sel", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--dry", action="store_true", help="build the data and print descriptive accuracies; no model is fitted")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(a.sel or out / "stage3_selection.json"))
    tags = [sel["selected_cnn"], sel["vit"]]
    ref, cells = load_cells(runs, tags, a.seeds)
    sm = None
    if not a.dry:
        try:
            import statsmodels.api as sm
        except ImportError:
            raise SystemExit("statsmodels is not installed in this environment: run  !\"{sys.executable}\" -m pip install statsmodels")

    coef_rows, joint_rows, acc_rows = [], [], []
    for tag in tags:
        arch = NAMES[tag]
        d = long_frame(ref, cells, tag)
        X = design(d)
        rank = np.linalg.matrix_rank(X.values)
        print(f"\n{arch}: {len(d):,} rows ({d['patient'].nunique()} patients, {len(a.seeds)} seeds, {len(PREPS)} inputs); "
              f"{X.shape[1]} coefficients, design rank {rank}; overall accuracy {d['correct'].mean():.4f}")
        assert rank == X.shape[1], "design matrix is rank deficient"
        acc = accuracy_table(d, arch)
        acc_rows.append(acc)
        print("  accuracy (share of correct decisions) by input, quality and camera:")
        print(acc.pivot_table(index="transform", columns=["quality", "camera"], values="accuracy").reindex(PREPS).round(4).to_string())
        if a.dry:
            continue
        t0 = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model = sm.GEE(d["correct"].values.astype(float), X.values, groups=d["patient"].values,
                           family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
            res = model.fit(maxiter=200)
        msgs = sorted({str(x.message)[:150] for x in w})
        for m in msgs:
            print("  statsmodels warning:", m)
        try:
            rho = float(np.ravel(res.cov_struct.dep_params)[0])
        except Exception:
            rho = np.nan
        names = list(X.columns)
        b = np.asarray(res.params, float); V = np.asarray(res.cov_params(), float)
        se = np.sqrt(np.diag(V)); z = b / se; p = 2 * norm.sf(np.abs(z))
        print(f"  fitted in {time.time() - t0:.0f} s; estimated exchangeable correlation {rho:.3f}")
        fam_of = {t: f for f, ts in FAMILIES.items() for t in ts}
        holm = {}
        for fam, ts in FAMILIES.items():
            idx = [names.index(t) for t in ts]
            for i, q in zip(idx, M.holm(p[idx])):
                holm[i] = float(q)
            sub = np.ix_(idx, idx)
            W = float(b[idx] @ np.linalg.solve(V[sub], b[idx]))
            joint_rows.append(dict(architecture=arch, family=fam, df=len(idx), wald_chi2=W, p=float(chi2.sf(W, len(idx)))))
        for i, nme in enumerate(names):
            coef_rows.append(dict(architecture=arch, family=fam_of.get(nme, "main effect" if nme != "intercept" else "intercept"),
                                  term=nme, coef=b[i], se=se[i], z=z[i], p=p[i], p_holm=holm.get(i, np.nan),
                                  odds_ratio=np.exp(b[i]), or_lo=np.exp(b[i] - 1.96 * se[i]), or_hi=np.exp(b[i] + 1.96 * se[i]),
                                  n_rows=len(d), n_patients=int(d["patient"].nunique()), working_corr=rho))
    pd.concat(acc_rows).to_csv(out / "stage3_table13_accuracy.csv", index=False)
    if a.dry:
        print("\n--dry: nothing fitted; saved stage3_table13_accuracy.csv")
        return
    cd, jd = pd.DataFrame(coef_rows), pd.DataFrame(joint_rows)
    cd.to_csv(out / "stage3_table13_gee.csv", index=False)
    jd.to_csv(out / "stage3_table13_joint.csv", index=False)
    print("\nInteraction terms (log odds of a correct decision; Holm p within each family of one architecture)")
    for arch in cd["architecture"].unique():
        print(f"\n{arch}")
        s = cd[(cd["architecture"] == arch) & cd["family"].isin(FAMILIES)]
        for _, r in s.iterrows():
            print(f"  {r['family']:20s} {r['term']:22s} coef {r['coef']:+.3f} (SE {r['se']:.3f})  OR {r['odds_ratio']:.2f} "
                  f"[{r['or_lo']:.2f}, {r['or_hi']:.2f}]  p {r['p']:.3f}  p_Holm {r['p_holm']:.3f}")
        for _, r in jd[jd["architecture"] == arch].iterrows():
            print(f"  joint Wald, {r['family']}: chi2({int(r['df'])}) = {r['wald_chi2']:.2f}, p = {r['p']:.3f} (exploratory)")
    print("\nsaved: stage3_table13_gee.csv, stage3_table13_joint.csv, stage3_table13_accuracy.csv")


if __name__ == "__main__":
    main()
