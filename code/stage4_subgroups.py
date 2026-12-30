"""stage4_subgroups.py - Stage 4 additions for CLAIM 2024 items 37 and 39.
  Table S10: confusion matrix of the winner ensemble at its validation-fixed 90%-sensitivity threshold on the test split (all images, high and low quality,
             Canon, Nikon): TP, FN, FP, TN, sensitivity, specificity, PPV with 95% patient-level cluster-bootstrap CIs.
  Table S11: performance by sex and by age band (test split): AUROC, sensitivity, specificity at the same threshold, with the paired difference
             female minus male (no age comparison: only the 60-and-over band has 30 or more positives).
Conventions as in Stage 4: ensemble = mean of the 5 sigmoid probabilities; threshold = the ensemble's own validation 90%-sensitivity threshold; 2,000 patient-level
cluster-bootstrap replicates (seed 0, same resample for every row); a cell with fewer than 30 positives (sensitivity, AUROC) or fewer than 30 predicted positives (PPV)
is descriptive only (no CI). Age bands were fixed before looking at any result: under 40, 40 to 59, 60 and over; images with missing age form their own row.
Sex coding as in stage0_tables.py (patient_sex 1 = male, 2 = female). Differences are exploratory (no multiplicity adjustment). Sex and age come from the label file
(BRSET_ROOT and BRSET_LABELS environment variables, or --root / --labels); only aggregate statistics are written, no image-level demographic data.

    !"{sys.executable}" stage4_subgroups.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4
Writes stage4_tableS10_cells.csv, stage4_tableS11_cells.csv, stage4_tableS11_delta.csv, paper/tableS10_paper.*, paper/tableS11_paper.*   (--n_boot 50 for a quick test)
"""
from __future__ import annotations
import argparse, os
from pathlib import Path

import numpy as np
import pandas as pd

from paper_tables import DAG, T, cell, write
from stage4_lib import build_units, load_split, patient_groups, pct, pval, resamples, units_of

MIN_N = 30


def wauc(y, s, w):
    m = w > 0; y, s, w = y[m], s[m], w[m]
    P = (w * (y == 1)).sum(); N = (w * (y == 0)).sum()
    if P == 0 or N == 0:
        return np.nan
    u, inv = np.unique(s, return_inverse=True)
    wp = np.bincount(inv, weights=w * (y == 1)); wn = np.bincount(inv, weights=w * (y == 0))
    return float((wp * (np.cumsum(wn) - wn + 0.5 * wn)).sum() / (P * N))


def rates(y, p, pred, w, m):
    ww = w * m
    tp = (ww * (pred & (y == 1))).sum(); fn = (ww * (~pred & (y == 1))).sum()
    fp = (ww * (pred & (y == 0))).sum(); tn = (ww * (~pred & (y == 0))).sum()
    d = lambda a, b: a / b if b > 0 else np.nan
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, sens=d(tp, tp + fn), spec=d(tn, tn + fp), ppv=d(tp, tp + fp),
                auroc=wauc(y, p, ww) if m.any() else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=None); ap.add_argument("--labels", default=None)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out or a.stage4); (out / "paper").mkdir(parents=True, exist_ok=True)
    val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test")
    ens = units_of(build_units(val, test), "ensemble")[0]
    y = test["y"].astype(int); p = ens["p"]; pred = p >= ens["thr"]; N = len(y)
    lq = test["low_quality"].astype(int)
    cam = pd.Series(test["camera_name"]).astype(str).str.strip().str.split().str[0].str.capitalize().values
    pid = np.asarray(test["patient_id"])
    root = a.root or os.environ.get("BRSET_ROOT", "data/brset"); lab = a.labels or os.environ.get("BRSET_LABELS", "labels.csv")
    df = pd.read_csv(Path(root) / lab); df.columns = [c.strip().lower() for c in df.columns]
    idc = [c for c in df.columns if "image_id" in c][0]
    df = df.drop_duplicates(idc).set_index(idc)
    for c in ("patient_age", "patient_sex"):
        assert c in df.columns, f"{c} not in the label file: {list(df.columns)}"
    d = df.loc[np.asarray(test["image_id"]), ["patient_age", "patient_sex"]]
    age = pd.to_numeric(d["patient_age"], errors="coerce").values; sex = d["patient_sex"].values
    print(f"test: {N} images, {int(y.sum())} positives; threshold {ens['thr']:.4f}; age missing for {int(np.isnan(age).sum())} images; sex values {pd.Series(sex).value_counts(dropna=False).to_dict()}")
    assert set(pd.Series(sex).dropna().unique()) <= {1, 2}, "unexpected sex coding"

    one = np.ones(N, bool)
    G10 = [("All images", one), ("High quality", lq == 0), ("Low quality", lq == 1), ("Canon", cam == "Canon"), ("Nikon", cam == "Nikon")]
    G11 = [("A. Sex", [("Male", sex == 1), ("Female", sex == 2)]),
           ("B. Age band (years)", [("Under 40", age < 40), ("40 to 59", (age >= 40) & (age < 60)), ("60 and over", age >= 60)] +
            ([("Age missing", np.isnan(age))] if np.isnan(age).any() else []))]
    groups = {n: m for n, m in G10}
    for _, lst in G11:
        groups.update({n: m for n, m in lst})
    names = list(groups); K = ["tp", "fn", "fp", "tn", "sens", "spec", "ppv", "auroc"]

    def stats(w):
        return np.array([[rates(y, p, pred, w, groups[n])[k] for k in K] for n in names])
    point = stats(np.ones(N))
    rep = np.full((a.n_boot, len(names), len(K)), np.nan)
    with np.errstate(all="ignore"):
        for b, idx in enumerate(resamples(pid, a.n_boot, a.seed)):
            rep[b] = stats(np.bincount(idx, minlength=N).astype(float))
            if (b + 1) % 500 == 0:
                print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)
    ix = {n: i for i, n in enumerate(names)}; kx = {k: i for i, k in enumerate(K)}
    rows = []
    for n in names:
        m = groups[n]; npos = int(y[m].sum()); npred = int((pred & m).sum())
        for k in K[4:]:
            desc = (k == "ppv" and npred < MIN_N) or (k != "ppv" and npos < MIN_N)
            e = point[ix[n], kx[k]]
            lo, hi = (np.nan, np.nan) if desc or not np.isfinite(e) else pct(rep[:, ix[n], kx[k]])
            rows.append(dict(group=n, stat=k, estimate=e, ci_lo=lo, ci_hi=hi, descriptive_only=desc, n_img=int(m.sum()), n_pat=len(set(pid[m])), n_pos=npos, n_pred_pos=npred,
                             tp=point[ix[n], 0], fn=point[ix[n], 1], fp=point[ix[n], 2], tn=point[ix[n], 3]))
    cd = pd.DataFrame(rows)
    deltas = []
    for pair in (("Female", "Male"),):
        for k in ("auroc", "sens", "spec"):
            i, j = ix[pair[0]], ix[pair[1]]
            desc = min(int(y[groups[pair[0]]].sum()), int(y[groups[pair[1]]].sum())) < MIN_N if k != "spec" else False
            dl = rep[:, i, kx[k]] - rep[:, j, kx[k]]
            lo, hi = (np.nan, np.nan) if desc else pct(dl)
            deltas.append(dict(minuend=pair[0], subtrahend=pair[1], stat=k, delta=point[i, kx[k]] - point[j, kx[k]], ci_lo=lo, ci_hi=hi, p_raw=np.nan if desc else pval(dl), descriptive_only=desc))
    dd = pd.DataFrame(deltas)
    cd[cd["group"].isin([n for n, _ in G10])].to_csv(out / "stage4_tableS10_cells.csv", index=False)
    cd[~cd["group"].isin([n for n, _ in G10]) | cd["group"].isin(["All images"])].to_csv(out / "stage4_tableS11_cells.csv", index=False); dd.to_csv(out / "stage4_tableS11_delta.csv", index=False)

    g = lambda n, k: cd[(cd["group"] == n) & (cd["stat"] == k)].iloc[0]
    pc = lambda r, nd=1, sc=100: cell(r["estimate"] * sc, r["ci_lo"] * sc, r["ci_hi"] * sc, nd, desc=bool(r["descriptive_only"]))
    t10 = T("tableS10_paper", "Table S10. Confusion matrix of the winner ensemble at the validation-fixed 90%-sensitivity threshold (test split).",
            ["Group", "Images (patients)", "TP", "FN", "FP", "TN", "Sensitivity, %", "Specificity, %", "PPV, %"], [2.6, 2.8, 1.3, 1.3, 1.3, 1.5, 3.4, 3.4, 3.4],
            [f"Test split, referable diabetic retinopathy, Stage 3 winner, 5-seed ensemble. Positive prediction = ensemble probability at or above the ensemble's own validation threshold ({ens['thr']:.4f}). "
             "TP, FN, FP, TN are counts of images. 95% patient-level cluster-bootstrap CIs (2,000 replicates).",
             f"{DAG} Descriptive only (fewer than {MIN_N} positives for sensitivity, fewer than {MIN_N} predicted positives for PPV). Camera is a proxy for acquisition centre."])
    t10.nlabel = 1
    for n, _ in G10:
        s, sp, pv = g(n, "sens"), g(n, "spec"), g(n, "ppv")
        t10.add(n, f"{int(s['n_img']):,} ({int(s['n_pat']):,})", f"{int(s['tp'])}", f"{int(s['fn'])}", f"{int(s['fp'])}", f"{int(s['tn']):,}", pc(s), pc(sp), pc(pv))
    write(t10, out / "paper")
    t11 = T("tableS11_paper", "Table S11. Performance by sex and age band (test split).",
            ["Group", "Images (patients)", "Positives", "AUROC", "Sensitivity, %", "Specificity, %"], [3.0, 3.0, 2.0, 3.6, 3.6, 3.6],
            ["Test split, referable diabetic retinopathy, Stage 3 winner, 5-seed ensemble, threshold fixed on validation (as Table S10). 95% patient-level cluster-bootstrap CIs (2,000 replicates; the same resample for every row). "
             "Sex from the dataset's patient_sex (1 = male, 2 = female). Age bands were fixed before any result was seen.",
             f"{DAG} Descriptive only (fewer than {MIN_N} positives). Differences (last row of each panel) are exploratory, unadjusted for multiplicity; patients can contribute images to several age bands, and the dataset records different sexes on different images for 19 patients, so sex and age are assigned per image. Age is missing for about a third of the images (own row)."])
    t11.nlabel = 1
    for title, lst in G11:
        t11.panel(title)
        for n, _ in lst:
            s, sp, au = g(n, "sens"), g(n, "spec"), g(n, "auroc")
            t11.add(n, f"{int(s['n_img']):,} ({int(s['n_pat']):,})", f"{int(s['n_pos'])}", cell(au["estimate"], au["ci_lo"], au["ci_hi"], 3, desc=bool(au["descriptive_only"])), pc(s), pc(sp))
        if not title.startswith("A"):
            continue                      # no age comparison: only the oldest band has 30 or more positives
        pair = ("Female", "Male")
        dg = {k: dd[(dd.minuend == pair[0]) & (dd.stat == k)].iloc[0] for k in ("auroc", "sens", "spec")}
        t11.add(f"{pair[0]} minus {pair[1].lower() if pair[1] == 'Under 40' else pair[1]}", "", "",
                cell(dg["auroc"]["delta"], dg["auroc"]["ci_lo"], dg["auroc"]["ci_hi"], 3, desc=bool(dg["auroc"]["descriptive_only"])),
                cell(dg["sens"]["delta"] * 100, dg["sens"]["ci_lo"] * 100, dg["sens"]["ci_hi"] * 100, 1, desc=bool(dg["sens"]["descriptive_only"])),
                cell(dg["spec"]["delta"] * 100, dg["spec"]["ci_lo"] * 100, dg["spec"]["ci_hi"] * 100, 1))
    write(t11, out / "paper")

    print("\nTable S10 (counts; sensitivity, specificity, PPV %)")
    for n, _ in G10:
        s, sp, pv = g(n, "sens"), g(n, "spec"), g(n, "ppv")
        print(f"  {n:13s} images {int(s['n_img']):5d} patients {int(s['n_pat']):5d}  TP {int(s['tp']):3d} FN {int(s['fn']):3d} FP {int(s['fp']):4d} TN {int(s['tn']):5d}  "
              f"sens {s['estimate'] * 100:5.1f} ({s['ci_lo'] * 100:5.1f}, {s['ci_hi'] * 100:5.1f})  spec {sp['estimate'] * 100:5.1f} ({sp['ci_lo'] * 100:5.1f}, {sp['ci_hi'] * 100:5.1f})  PPV {pv['estimate'] * 100:5.1f} ({pv['ci_lo'] * 100:5.1f}, {pv['ci_hi'] * 100:5.1f})")
    print("\nTable S11 (positives; AUROC; sensitivity %; specificity %)")
    for title, lst in G11:
        for n, _ in lst:
            s, sp, au = g(n, "sens"), g(n, "spec"), g(n, "auroc")
            print(f"  {n:12s} images {int(s['n_img']):5d} patients {int(s['n_pat']):5d} pos {int(s['n_pos']):4d}  AUROC {au['estimate']:.3f} ({au['ci_lo']:.3f}, {au['ci_hi']:.3f})  "
                  f"sens {s['estimate'] * 100:5.1f} ({s['ci_lo'] * 100:5.1f}, {s['ci_hi'] * 100:5.1f})  spec {sp['estimate'] * 100:5.1f} ({sp['ci_lo'] * 100:5.1f}, {sp['ci_hi'] * 100:5.1f})")
    print("\nDifferences (exploratory)")
    for _, r in dd.iterrows():
        sc = 1 if r["stat"] == "auroc" else 100
        print(f"  {r['minuend']} minus {r['subtrahend']}  {r['stat']:6s} {r['delta'] * sc:+7.3f} ({r['ci_lo'] * sc:+7.3f}, {r['ci_hi'] * sc:+7.3f})  p {r['p_raw']:.4f}")
    print("\nsaved Table S10 and S11 files in", out)


if __name__ == "__main__":
    main()
