"""stage4_conformal_camera.py - Stage 4, E4.6: conformal prediction within camera and under cross-camera shift. Supplementary Table S6.

Models: the Stage 2 camera-transfer models of ONE architecture (default EfficientNet-B3), RGB input, 5 seeds each, as in stage2_camera.py:
  trained on Canon only  dr_<arch>_rgb_trainCanon_s<seed>
  trained on Nikon only  dr_<arch>_rgb_trainNikon_s<seed>
  pooled (both cameras)  dr_<arch>_rgb_s<seed>
For each training set the 5 seeds form a deep ensemble (p = mean of the 5 sigmoid outputs, as in Stage 4). NOTE: these models use RGB input, not the green-channel input of the
Stage 3 winner, because no single-camera models were trained for the winner. This is a deviation from the registered "Stage 3 winner" model and is stated in the table notes.
For each TEST camera Y (Canon, Nikon; test images of that camera only) five settings are compared:
  1 within camera        model trained on Y, calibrated on the validation images of Y
  2 cross, source-cal.   model trained on the OTHER camera, calibrated on that camera's validation images (the usual practice; exchangeability is violated)
  3 cross, target-cal.   model trained on the OTHER camera, calibrated on the validation images of Y (needs labelled target images)
  4 pooled, all          pooled model, calibrated on all validation images
  5 pooled, per camera   pooled model, calibrated on the validation images of Y
Split conformal with score 1 - p(true class), alpha = 0.10 and 0.05, as in stage4_conformal.py. Methods: marginal and class-conditional (the quality x class Mondrian method is not used: too few
low-quality positives per camera). A class-conditional stratum with fewer than 30 calibration images uses the marginal quantile (reported). Coverage is overall, among positives, among negatives;
also mean set size and share of empty sets. 95% CIs: patient-level cluster bootstrap on the test split (2,000 replicates), calibration quantiles fixed. Cells with fewer than 30 test positives are
descriptive only. Camera is a proxy for acquisition centre; the cameras also differ in prevalence and quality mix.

    !"{sys.executable}" stage4_conformal_camera.py --runs C:/brset_runs --out C:/brset_runs/stage4
Writes stage4_tableS6_cells.csv, stage4_tableS6_calibration.csv, paper/tableS6_paper.*   (--arch resnet50 etc. for another architecture; --n_boot 50 for a quick test)
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from paper_tables import DAG, STAR, T, cell, write
from stage4_conformal import boot_means, quantile, resample_counts
from stage4_lib import pct

ALPHAS = [0.10, 0.05]
CAMS = ["Canon", "Nikon"]
METHODS = ["marginal", "class_conditional"]
MIN_N = 30
SETTINGS = ["within camera", "cross camera, source calibration", "cross camera, target calibration", "pooled model, all validation images", "pooled model, per-camera calibration"]
STATS = ["coverage", "size", "empty"]
MASKS = ["all", "positives", "negatives"]


def cam_of(s):
    return pd.Series(s).astype(str).str.strip().str.split().str[0].str.capitalize().values


def load(runs, tag, train, seeds):
    name = (lambda s: f"dr_{tag}_rgb_s{s}") if train == "pooled" else (lambda s: f"dr_{tag}_rgb_train{train}_s{s}")
    out = {}
    for split in ("val", "test"):
        P = []
        for s in seeds:
            f = runs / name(s) / f"preds_{split}.csv"
            assert f.exists(), f"missing {f}"
            d = pd.read_csv(f).sort_values("image_id").reset_index(drop=True)
            if s == seeds[0]:
                ref = d
            assert (d.image_id.values == ref.image_id.values).all(), f"image order differs in {f}"
            P.append(expit(d["logit_0"].values.astype(np.float64)))
        out[split] = dict(p=np.mean(P, 0), y=ref["y_0"].values.astype(int), cam=cam_of(ref["camera_name"]), patient=ref["patient_id"].values, image=ref["image_id"].values)
    return out


def qs(pc, yc, alpha, method):
    sc = np.where(yc == 1, 1 - pc, pc)
    qm = quantile(sc, alpha)
    if method == "marginal":
        return np.array([qm, qm]), [len(sc), len(sc), False]
    n = [int((yc == k).sum()) for k in (0, 1)]
    q = np.array([quantile(sc[yc == k], alpha) if n[k] >= MIN_N else qm for k in (0, 1)])
    return q, [n[0], n[1], bool(min(n) < MIN_N)]


def sets(pt, q):
    return np.stack([pt <= q[0], (1 - pt) <= q[1]], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="stage4")
    ap.add_argument("--arch", default="efficientnet_b3"); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "paper").mkdir(exist_ok=True)
    M_ = {t: load(runs, a.arch, t, a.seeds) for t in ("Canon", "Nikon", "pooled")}
    ref = M_["pooled"]
    for t in ("Canon", "Nikon"):
        assert (M_[t]["test"]["image"] == ref["test"]["image"]).all() and (M_[t]["val"]["image"] == ref["val"]["image"]).all()
    yt, ct, pat = ref["test"]["y"], ref["test"]["cam"], ref["test"]["patient"]
    yv, cv = ref["val"]["y"], ref["val"]["cam"]
    assert set(ct) == set(CAMS)
    print(f"architecture {a.arch}; test: {len(yt)} images; " + "; ".join(f"{c} {int((ct == c).sum())} images ({int(yt[ct == c].sum())} positives)" for c in CAMS))
    print("validation: " + "; ".join(f"{c} {int((cv == c).sum())} images ({int(yv[cv == c].sum())} positives)" for c in CAMS))
    other = {"Canon": "Nikon", "Nikon": "Canon"}
    rows_X, keys, calrows = [], [], []
    for alpha in ALPHAS:
        for Y in CAMS:
            X = other[Y]
            spec = {SETTINGS[0]: (Y, Y), SETTINGS[1]: (X, X), SETTINGS[2]: (X, Y), SETTINGS[3]: ("pooled", None), SETTINGS[4]: ("pooled", Y)}
            for setting, (model, calcam) in spec.items():
                v, t = M_[model]["val"], M_[model]["test"]
                sel = np.ones(len(yv), bool) if calcam is None else (cv == calcam)
                for method in METHODS:
                    q, info = qs(v["p"][sel], v["y"][sel], alpha, method)
                    S = sets(t["p"], q); size = S.sum(1)
                    rows_X += [S[np.arange(len(yt)), yt].astype(float), size.astype(float), (size == 0).astype(float)]
                    keys += [(alpha, Y, setting, method, s_) for s_ in STATS]
                    calrows.append(dict(alpha=alpha, test_camera=Y, setting=setting, method=method, model=model, calibration="all" if calcam is None else calcam,
                                        n_cal_neg=info[0], n_cal_pos=info[1], fallback_to_marginal=info[2], q_neg=q[0], q_pos=q[1]))
    masks = []
    for Y in CAMS:
        masks += [ct == Y, (ct == Y) & (yt == 1), (ct == Y) & (yt == 0)]
    W = resample_counts(pat, a.n_boot, a.seed)
    point, reps = boot_means(np.array(rows_X), np.array(masks), W)
    cells = []
    for k, (alpha, Y, setting, method, st) in enumerate(keys):
        for mi, mname in enumerate(MASKS):
            gi = CAMS.index(Y) * 3 + mi
            npos = int(yt[masks[gi]].sum())
            desc = (mname != "negatives") and (npos < MIN_N)
            lo, hi = pct(reps[:, k, gi])
            cells.append(dict(alpha=alpha, test_camera=Y, setting=setting, method=method, stat=st, group=mname, estimate=point[k, gi],
                              ci_lo=lo, ci_hi=hi, n_img=int(masks[gi].sum()), n_pos=npos, descriptive_only=bool(desc)))
    cd = pd.DataFrame(cells); cd.to_csv(out / "stage4_tableS6_cells.csv", index=False)
    pd.DataFrame(calrows).to_csv(out / "stage4_tableS6_calibration.csv", index=False)

    g = lambda al, Y, se, me, st, gr: cd[np.isclose(cd["alpha"], al) & (cd["test_camera"] == Y) & (cd["setting"] == se) & (cd["method"] == me) & (cd["stat"] == st) & (cd["group"] == gr)].iloc[0]
    cal = pd.DataFrame(calrows)
    head = ["Test camera", "Setting", "Calibration images (neg / pos)", "Coverage, all", "Coverage, positives", "Coverage, negatives", "Mean set size", "Empty sets, %"]
    notes = [f"Test split, referable diabetic retinopathy, deep ensembles of 5 seeds of {a.arch} with RGB input from the Stage 2 camera-transfer experiment (not the green-channel Stage 3 winner, for which no single-camera "
             "models exist). Class-conditional split conformal prediction, score 1 minus the probability of the true class; target coverage 90% at alpha = 0.10 and 95% at alpha = 0.05. "
             "Within camera: model trained on the test camera and calibrated on its validation images. Cross camera: model trained on the other camera, calibrated on the other camera's validation images "
             "(source calibration) or on the validation images of the test camera (target calibration). Pooled: model trained on both cameras, calibrated on all validation images or on those of the test camera. "
             "95% patient-level cluster-bootstrap CIs on the test split (2,000 replicates); calibration quantiles fixed.",
             f"{DAG} Fewer than {MIN_N} test positives in the group: estimate only, no CI. Camera is a proxy for acquisition centre; the cameras also differ in prevalence and image quality. "
             f"Marginal-quantile results and calibration-set sizes are in stage4_tableS6_cells.csv and stage4_tableS6_calibration.csv. Class-conditional strata with fewer than {MIN_N} calibration images use the marginal quantile."]
    t = T("tableS6_paper", "Table S6. Conformal prediction within camera and under cross-camera shift.", head, [2.0, 8.4, 3.0, 2.8, 3.0, 3.0, 2.2, 2.2], notes)
    t.nlabel = 2
    for al in ALPHAS:
        t.panel(f"{'A' if al == 0.10 else 'B'}. Class-conditional prediction sets, alpha = {al:.2f} (target coverage {100 * (1 - al):.0f}%)")
        for Y in CAMS:
            for se in SETTINGS:
                c0 = cal[np.isclose(cal["alpha"], al) & (cal["test_camera"] == Y) & (cal["setting"] == se) & (cal["method"] == "class_conditional")].iloc[0]
                r = [Y, se, f"{c0['n_cal_neg']:,} / {c0['n_cal_pos']}"]
                for gr in MASKS:
                    x = g(al, Y, se, "class_conditional", "coverage", gr)
                    r.append(cell(x["estimate"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, 1, desc=bool(x["descriptive_only"])))
                x = g(al, Y, se, "class_conditional", "size", "all"); r.append(cell(x["estimate"], x["ci_lo"], x["ci_hi"], 2))
                x = g(al, Y, se, "class_conditional", "empty", "all"); r.append(cell(x["estimate"] * 100, x["ci_lo"] * 100, x["ci_hi"] * 100, 1))
                t.add(*r)
    write(t, out / "paper")

    print("\nCoverage % (95% CI): all / positives / negatives; mean set size; empty-set share %")
    for al in ALPHAS:
        print(f"\nalpha = {al:.2f} (target {100 * (1 - al):.0f}%)")
        for me in METHODS:
            for Y in CAMS:
                for se in SETTINGS:
                    line = f"  {me[:5]:5s} {Y:5s} {se:40s}"
                    for gr in MASKS:
                        x = g(al, Y, se, me, "coverage", gr)
                        line += f" {x['estimate'] * 100:5.1f} ({x['ci_lo'] * 100:5.1f},{x['ci_hi'] * 100:5.1f}){'+' if x['descriptive_only'] else ' '}"
                    line += f"  size {g(al, Y, se, me, 'size', 'all')['estimate']:.3f}  empty {g(al, Y, se, me, 'empty', 'all')['estimate'] * 100:4.1f}"
                    print(line)
    print("\n(+ = fewer than 30 test positives: descriptive only)\nCalibration sets (class-conditional):")
    print(cal[(cal["method"] == "class_conditional") & (cal["alpha"] == 0.10)][["test_camera", "setting", "model", "calibration", "n_cal_neg", "n_cal_pos", "fallback_to_marginal"]].to_string(index=False))
    print("\nsaved Table S6 files in", out)


if __name__ == "__main__":
    main()
