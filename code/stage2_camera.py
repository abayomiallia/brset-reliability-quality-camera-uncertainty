"""stage2_camera.py - E2.5 camera transfer with prevalence-aware calibration (Tables 8, 9, 10 and Figure 9).

Models (4 architectures x 5 seeds each):
  Canon-trained  dr_<arch>_rgb_trainCanon_s<seed>   (run_e25.py)
  Nikon-trained  dr_<arch>_rgb_trainNikon_s<seed>   (run_e25.py)
  pooled         dr_<arch>_rgb_s<seed>              (Stage 1)
Each is evaluated on the Canon test images and on the Nikon test images (all quality levels). Thresholds are the
validation-fixed 90%-sensitivity thresholds of each run (single-camera runs: from their own camera's validation images).

Uncertainty: patient-level cluster bootstrap over the whole test set (2000 replicates); in each replicate the images are
then split by camera and the metrics are averaged over the 5 seeds. Differences between models are computed inside each
replicate (paired: same patients, same images).

Table 8   within-camera results (Canon->Canon, Nikon->Nikon, and the pooled model on each camera)
Table 9   cross-camera matrix with the change relative to the within-camera model (cross minus within), AUROC, AUPRC, sensitivity, ECE
Table 10  ECE decomposition of the cross-camera cells:
            excess ECE = ECE(cross) - ECE(within-camera model on the same target images)
            prior-shift part = ECE(cross) - ECE(cross after prior-shift correction)
            residual = ECE(cross after correction) - ECE(within)
          Prior-shift correction (Saerens et al. 2002): add log-odds(target prevalence) - log-odds(source training prevalence)
          to every logit. Target prevalence comes from the target camera's TRAIN and VALIDATION labels, never from its test
          labels. If a run was trained with --pos_weight the source prior is taken as 0.5. As a second, more flexible reference the
          intercept is also fitted by maximum likelihood on the target camera's validation images ("intercept fit").
          Share of the excess due to prior shift = prior-shift part / excess (reported only in replicates where the excess > 0.005).
Figure 9  heatmaps (training set x test camera) of AUROC and ECE for each architecture
Size-matched control (optional, if the runs from run_e25.py --control exist: Canon-only models trained on a patient-level subsample of
Canon with the same number of training images and positives as Nikon):
  Table 9b / Figure 9b  2 x 2 comparison at EQUAL training size: (Canon-matched, Nikon) x (Canon test, Nikon test). The cross minus within
            difference is now free of the training-size difference. For the Canon test images the full-size Canon model is added as a
            "size effect" row (full-size minus matched Canon on the same images).

    !"{sys.executable}" stage2_camera.py --runs C:/brset_runs --out C:/brset_runs/stage2
Needs e25_camera_counts.csv (from stage2_camera_counts.py) in --out. Use --n_boot 200 for a quick test.
Writes e25_table8_within.csv, e25_table9_matrix.csv, e25_table10_ece_decomposition.csv, e25_bootstrap.npz, e25_figure9_heatmap.png/pdf
(and, with the control runs, e25_table9b_size_matched.csv, e25_figure9b_size_matched.png/pdf).
In the figures an asterisk marks a difference whose 95% interval excludes 0.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import metrics as M
from stage2_degrade import fast_ap, fast_auc

MODELS = {"ResNet-50": "resnet50", "DenseNet-121": "densenet121", "EfficientNet-B3": "efficientnet_b3", "ViT-B/16": "vit_base_patch16_224"}
TRAINS = ["Canon", "Nikon", "pooled"]
CAMS = ["Canon", "Nikon"]
CTRL = "CanonMatched"
KEYS = ["auroc", "auprc", "sens", "spec", "brier", "ece", "ece_prior", "ece_fit"]
KI = {k: i for i, k in enumerate(KEYS)}


def cam_of(s):
    return s.astype(str).str.split().str[0].str.capitalize()


def run_name(tag, train, s):
    if train == "pooled":
        return f"dr_{tag}_rgb_s{s}"
    return f"dr_{tag}_rgb_trainCanonMatchNikon_s{s}" if train == CTRL else f"dr_{tag}_rgb_train{train}_s{s}"


def logit(p):
    return np.log(p / (1 - p))


def fit_intercept(lv, yv):
    f = lambda b: float(np.mean(np.logaddexp(0, lv + b) - yv * (lv + b)))
    return float(minimize_scalar(f, bounds=(-10, 10), method="bounded").x)


def load_all(runs, seeds, counts):
    ref = pd.read_csv(runs / "dr_resnet50_rgb_s0" / "preds_test.csv").sort_values("image_id").reset_index(drop=True)
    vref = pd.read_csv(runs / "dr_resnet50_rgb_s0" / "preds_val.csv").sort_values("image_id").reset_index(drop=True)
    ref["cam"] = cam_of(ref.camera_name); vref["cam"] = cam_of(vref.camera_name)
    y, ycam = ref.y_0.values.astype(int), ref.cam.values
    yv, vcam = vref.y_0.values.astype(int), vref.cam.values
    # prevalence from counts file (train and validation labels of the target camera; train prevalence of the source camera)
    c = counts.copy(); c["cam"] = cam_of(c.camera)
    prev_tr = {k: g[g.split == "train"].positives.sum() / g[g.split == "train"].images.sum() for k, g in c.groupby("cam")}
    prev_tv = {k: g[g.split.isin(["train", "val"])].positives.sum() / g[g.split.isin(["train", "val"])].images.sum() for k, g in c.groupby("cam")}
    prev_te = {k: float(y[ycam == k].mean()) for k in CAMS}
    R, missing = {}, []
    for lab, tag in MODELS.items():
        for tr in TRAINS + [CTRL]:
            for s in seeds:
                d = runs / run_name(tag, tr, s)
                if not (d / "preds_test.csv").exists():
                    if tr != CTRL:
                        missing.append(d.name)
                    continue
                te = pd.read_csv(d / "preds_test.csv").sort_values("image_id").reset_index(drop=True)
                va = pd.read_csv(d / "preds_val.csv").sort_values("image_id").reset_index(drop=True)
                assert (te.image_id.values == ref.image_id.values).all() and (va.image_id.values == vref.image_id.values).all(), d.name
                cfgf = d / "config.json"
                pwt = bool(json.load(open(cfgf)).get("pos_weight", False)) if cfgf.exists() else False
                pi = None
                if tr == CTRL and (d / "matched_subsample.json").exists():
                    mi = json.load(open(d / "matched_subsample.json"))[0]
                    pi = mi["positives"] / mi["images"]             # prevalence of the Canon subsample the model was trained on
                R[(lab, tr, s)] = dict(lt=te.logit_0.values, lv=va.logit_0.values, thr=json.load(open(d / "thr.json"))["sens90"], pw=pwt, pi=pi)
    return ref, y, ycam, yv, vcam, prev_tr, prev_tv, prev_te, R, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="stage2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figs_only", action="store_true")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    counts = pd.read_csv(out / "e25_camera_counts.csv")
    ref, y, ycam, yv, vcam, prev_tr, prev_tv, prev_te, R, missing = load_all(runs, a.seeds, counts)
    if missing:
        print(f"{len(missing)} runs missing (cells use the seeds that exist): " + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))
    seeds_of = {(l, tr): [s for s in a.seeds if (l, tr, s) in R] for l in MODELS for tr in TRAINS + [CTRL]}
    for k, v in seeds_of.items():
        assert v or k[1] == CTRL, f"no runs at all for {k}"
    have_ctrl = all(seeds_of[(l, CTRL)] for l in MODELS)
    print("size-matched control runs found:", {l: len(seeds_of[(l, CTRL)]) for l in MODELS} if have_ctrl else "none (Table 9b and Figure 9b are skipped)")
    print("training prevalence:", {k: round(v, 4) for k, v in prev_tr.items()}, "| train+val prevalence:", {k: round(v, 4) for k, v in prev_tv.items()},
          "| test prevalence:", {k: round(v, 4) for k, v in prev_te.items()})
    if any(r["pw"] for r in R.values()):
        print("NOTE: some runs used pos_weight; their source prior is taken as 0.5")

    # probabilities per (model, train, seed, target camera): raw, prior-shift corrected, intercept fitted on target validation images
    PR = {}
    for (l, tr, s), r in R.items():
        for t in CAMS:
            p_raw = M.sigmoid(r["lt"])
            if (tr in CAMS and tr != t) or (tr == CTRL and t == "Nikon"):
                pi_s = 0.5 if r["pw"] else (r["pi"] if r.get("pi") else prev_tr[tr])
                b_prior = logit(prev_tv[t]) - logit(pi_s)
                m = vcam == t
                b_fit = fit_intercept(r["lv"][m], yv[m])
                PR[(l, tr, s, t)] = (p_raw, M.sigmoid(r["lt"] + b_prior), M.sigmoid(r["lt"] + b_fit), b_prior, b_fit)
            else:
                PR[(l, tr, s, t)] = (p_raw, p_raw, p_raw, 0.0, 0.0)

    cells = [(l, tr, t) for l in MODELS for tr in TRAINS + ([CTRL] if have_ctrl else []) for t in CAMS]
    patients = ref.patient_id.values
    by_pat = list(pd.Series(np.arange(len(ref))).groupby(patients).apply(lambda s: s.values))
    cam_idx = {t: np.where(ycam == t)[0] for t in CAMS}

    def cellvec(l, tr, t, idx):
        yy = y[idx]
        pos, neg = int(yy.sum()), int(len(yy) - yy.sum())
        out_ = np.full((len(seeds_of[(l, tr)]), len(KEYS)), np.nan)
        for si, s in enumerate(seeds_of[(l, tr)]):
            p0, p1, p2, _, _ = PR[(l, tr, s, t)]
            p = p0[idx]; thr = R[(l, tr, s)]["thr"]
            if pos and neg:
                out_[si, 0], out_[si, 1] = fast_auc(yy, p), fast_ap(yy, p)
            if pos:
                out_[si, 2] = ((p >= thr) & (yy == 1)).sum() / pos
            if neg:
                out_[si, 3] = ((p < thr) & (yy == 0)).sum() / neg
            out_[si, 4] = float(np.mean((p - yy) ** 2))
            out_[si, 5] = M.ece_binary(yy, p)
            out_[si, 6] = M.ece_binary(yy, p1[idx]); out_[si, 7] = M.ece_binary(yy, p2[idx])
        return out_.mean(0)

    npz = out / "e25_bootstrap.npz"
    z = np.load(npz, allow_pickle=False) if npz.exists() else None
    cell_ids = np.array(["|".join(c) for c in cells])
    if a.figs_only and z is not None and "cells" in z.files and list(z["cells"]) == list(cell_ids):
        point, rep = z["point"], z["rep"]
    else:
        if a.figs_only:
            print("saved bootstrap does not match the current set of runs: recomputing it")
        point = np.array([cellvec(l, tr, t, cam_idx[t]) for (l, tr, t) in cells])               # cells x K
        rng = np.random.default_rng(a.seed)
        rep = np.zeros((a.n_boot, len(cells), len(KEYS)))
        for b in range(a.n_boot):
            idx = np.concatenate([by_pat[i] for i in rng.integers(0, len(by_pat), len(by_pat))])
            ic = {t: idx[ycam[idx] == t] for t in CAMS}
            for ci, (l, tr, t) in enumerate(cells):
                rep[b, ci] = cellvec(l, tr, t, ic[t])
            if (b + 1) % 100 == 0:
                print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)
        np.savez(npz, point=point, rep=rep, cells=cell_ids)
    ix = {c: i for i, c in enumerate(cells)}
    pct = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5]))

    # ---------------- Table 8 (within-camera) and Table 9 (matrix)
    ntab = {t: (int((ycam == t).sum()), int(ref.patient_id[ycam == t].nunique()), int(y[ycam == t].sum())) for t in CAMS}
    t8, t9 = [], []
    for l in MODELS:
        for t in CAMS:
            for tr in TRAINS:
                if tr in CAMS and tr != t:
                    continue
                i = ix[(l, tr, t)]
                row = dict(model=l, trained_on=tr, test_camera=t, n_img=ntab[t][0], n_pat=ntab[t][1], n_pos=ntab[t][2], seeds=len(seeds_of[(l, tr)]))
                for k in KEYS[:6]:
                    lo, hi = pct(rep[:, i, KI[k]]); row[k] = point[i, KI[k]]; row[k + "_lo"] = lo; row[k + "_hi"] = hi
                t8.append(row)
        for t in CAMS:
            w = ix[(l, t, t)]
            for tr in TRAINS:
                i = ix[(l, tr, t)]
                row = dict(model=l, trained_on=tr, test_camera=t, kind="within" if tr == t else ("pooled" if tr == "pooled" else "cross"),
                           n_img=ntab[t][0], n_pos=ntab[t][2])
                for k in ("auroc", "auprc", "sens", "ece"):
                    j = KI[k]; lo, hi = pct(rep[:, i, j]); row[k] = point[i, j]; row[k + "_lo"] = lo; row[k + "_hi"] = hi
                    d = rep[:, i, j] - rep[:, w, j]; dlo, dhi = pct(d)
                    row["d_" + k] = point[i, j] - point[w, j]; row["d_" + k + "_lo"] = dlo; row["d_" + k + "_hi"] = dhi
                t9.append(row)
    t8, t9 = pd.DataFrame(t8), pd.DataFrame(t9)
    t8.to_csv(out / "e25_table8_within.csv", index=False); t9.to_csv(out / "e25_table9_matrix.csv", index=False)

    # ---------------- Table 10 (ECE decomposition, cross cells; full-size models and, with the control, equal-size models)
    t10 = []
    specs = [("full size", "Canon", "Nikon", "Nikon"), ("full size", "Nikon", "Canon", "Canon")]
    if have_ctrl:
        specs += [("equal size", CTRL, "Nikon", "Nikon"), ("equal size", "Nikon", "Canon", CTRL)]
    pi_ctrl = {l: float(np.mean([R[(l, CTRL, s)]["pi"] for s in seeds_of[(l, CTRL)] if R[(l, CTRL, s)]["pi"]])) for l in MODELS} if have_ctrl else {}
    for design, src, t, wtr in specs:
        for l in MODELS:
            i, w = ix[(l, src, t)], ix[(l, wtr, t)]
            e_w, e_c, e_p, e_f = (point[w, KI["ece"]], point[i, KI["ece"]], point[i, KI["ece_prior"]], point[i, KI["ece_fit"]])
            Ew, Ec, Ep, Ef = (rep[:, w, KI["ece"]], rep[:, i, KI["ece"]], rep[:, i, KI["ece_prior"]], rep[:, i, KI["ece_fit"]])
            exc, part, resid = Ec - Ew, Ec - Ep, Ep - Ew
            share = np.where(exc > 0.005, part / np.where(exc > 0.005, exc, 1), np.nan)
            src_name = "Canon (size-matched)" if src == CTRL else src
            row = dict(design=design, model=l, direction=f"{src_name} to {t}", prev_source_train=pi_ctrl[l] if src == CTRL else prev_tr[src],
                       prev_target_trainval=prev_tv[t], prev_target_test=prev_te[t],
                       ece_within=e_w, ece_cross_raw=e_c, ece_after_prior_shift=e_p, ece_after_intercept_fit=e_f,
                       excess=e_c - e_w, prior_shift_part=e_c - e_p, residual=e_p - e_w,
                       share_prior=(e_c - e_p) / (e_c - e_w) if (e_c - e_w) > 0.005 else np.nan,
                       share_valid_pct=100 * float(np.mean(~np.isnan(share))))
            for nm, v in (("ece_within", Ew), ("ece_cross_raw", Ec), ("ece_after_prior_shift", Ep), ("ece_after_intercept_fit", Ef),
                          ("excess", exc), ("prior_shift_part", part), ("residual", resid), ("share_prior", share)):
                lo, hi = pct(v) if np.isfinite(v).any() else (np.nan, np.nan); row[nm + "_lo"] = lo; row[nm + "_hi"] = hi
            t10.append(row)
    t10 = pd.DataFrame(t10)
    t10.to_csv(out / "e25_table10_ece_decomposition.csv", index=False)

    # ---------------- Table 9b (size-matched control)
    t9b = None
    if have_ctrl:
        rows9 = []
        for l in MODELS:
            for t in CAMS:
                within_eq, cross_eq = (CTRL, "Nikon") if t == "Canon" else ("Nikon", CTRL)
                w = ix[(l, within_eq, t)]
                entries = [(within_eq, "within (equal size)"), (cross_eq, "cross (equal size)")] + ([("Canon", "size effect (full-size Canon)")] if t == "Canon" else [])
                for tr, kind in entries:
                    i = ix[(l, tr, t)]
                    row = dict(model=l, trained_on=tr, test_camera=t, kind=kind, n_img=ntab[t][0], n_pos=ntab[t][2], seeds=len(seeds_of[(l, tr)]))
                    for k in ("auroc", "auprc", "sens", "ece"):
                        j = KI[k]; lo, hi = pct(rep[:, i, j]); row[k] = point[i, j]; row[k + "_lo"] = lo; row[k + "_hi"] = hi
                        d = rep[:, i, j] - rep[:, w, j]; dlo, dhi = pct(d)
                        row["d_" + k] = point[i, j] - point[w, j]; row["d_" + k + "_lo"] = dlo; row["d_" + k + "_hi"] = dhi
                    rows9.append(row)
        t9b = pd.DataFrame(rows9)
        t9b.to_csv(out / "e25_table9b_size_matched.csv", index=False)

    # ---------------- printouts
    f = lambda r, k, nd=3: f"{r[k]:.{nd}f} ({r[k + '_lo']:.{nd}f}, {r[k + '_hi']:.{nd}f})"
    print(f"\nTest sets: " + ", ".join(f"{t}: {ntab[t][0]} images, {ntab[t][1]} patients, {ntab[t][2]} positives" for t in CAMS))
    print("\nTable 8 (within-camera; AUROC, sensitivity, ECE)")
    print(pd.DataFrame({"model": t8.model, "trained on": t8.trained_on, "tested on": t8.test_camera, "AUROC": [f(r, "auroc") for _, r in t8.iterrows()],
                        "sens": [f(r, "sens") for _, r in t8.iterrows()], "ECE": [f(r, "ece") for _, r in t8.iterrows()]}).to_string(index=False))
    print("\nTable 9 (cross-camera, change relative to the within-camera model on the same test images)")
    c9 = t9[t9.kind != "within"]
    print(pd.DataFrame({"model": c9.model, "trained on": c9.trained_on, "tested on": c9.test_camera,
                        "AUROC": [f(r, "auroc") for _, r in c9.iterrows()], "dAUROC": [f(r, "d_auroc") for _, r in c9.iterrows()],
                        "dECE": [f(r, "d_ece", 4) for _, r in c9.iterrows()]}).to_string(index=False))
    print("\nTable 10 (ECE decomposition)")
    print(pd.DataFrame({"design": t10.design, "model": t10.model, "direction": t10.direction, "ECE within": [f(r, "ece_within", 4) for _, r in t10.iterrows()],
                        "ECE cross raw": [f(r, "ece_cross_raw", 4) for _, r in t10.iterrows()],
                        "after prior shift": [f(r, "ece_after_prior_shift", 4) for _, r in t10.iterrows()],
                        "after intercept fit": [f(r, "ece_after_intercept_fit", 4) for _, r in t10.iterrows()],
                        "prior part": [f(r, "prior_shift_part", 4) for _, r in t10.iterrows()],
                        "share": [("n/a" if np.isnan(r.share_prior) else f"{r.share_prior:.2f} ({r.share_prior_lo:.2f}, {r.share_prior_hi:.2f}), valid {r.share_valid_pct:.0f}%")
                                  for _, r in t10.iterrows()]}).to_string(index=False))
    if t9b is not None:
        print("\nTable 9b (equal training size; change relative to the within-camera model of the same size on the same test images)")
        c = t9b[t9b.kind != "within (equal size)"]
        print(pd.DataFrame({"model": c.model, "trained on": c.trained_on, "tested on": c.test_camera, "kind": c.kind,
                            "AUROC": [f(r, "auroc") for _, r in c.iterrows()], "dAUROC": [f(r, "d_auroc") for _, r in c.iterrows()],
                            "dECE": [f(r, "d_ece", 4) for _, r in c.iterrows()]}).to_string(index=False))
        figure9(t9b[t9b.kind != "size effect (full-size Canon)"], out, trains=[CTRL, "Nikon"], ylabels=["Canon\n(size-matched)", "Nikon"],
                within={(CTRL, "Canon"), ("Nikon", "Nikon")}, name="e25_figure9b_size_matched",
                note="Bold: within-camera model. Both training sets have the same size. Numbers in brackets: cross-camera value minus the within-camera model on the same test images. "
                     "* the 95% interval of the difference excludes 0. Means over 5 seeds.")
    figure9(t9, out)
    print("\nsaved e25_table8_within.csv, e25_table9_matrix.csv, e25_table10_ece_decomposition.csv, e25_bootstrap.npz, e25_figure9_heatmap.png/pdf in", out)


def figure9(t9, out, trains=None, ylabels=None, within=None, name="e25_figure9_heatmap", note=None):
    trains = trains or TRAINS
    ylabels = ylabels or ["Canon", "Nikon", "Pooled"]
    within = within if within is not None else {("Canon", "Canon"), ("Nikon", "Nikon")}
    note = note or ("Bold: within-camera model. Numbers in brackets: cross-camera or pooled value minus the within-camera model on the same test images. "
                    "* the 95% interval of the difference excludes 0. Means over 5 seeds; intervals are in Table 9.")
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 1.2 + 1.3 * len(trains)), constrained_layout=True)
    rows = (("auroc", "AUROC", "viridis"), ("ece", "ECE (equal-mass)", "viridis_r"))
    get = lambda g, tr, t, col: g[(g.trained_on == tr) & (g.test_camera == t)][col].iloc[0]
    for r, (k, ttl, cmap) in enumerate(rows):
        sub = t9[t9.model.isin(MODELS)]
        lo, hi = sub[k].min(), sub[k].max()
        pad = 0.15 * (hi - lo + 1e-9)
        vmin, vmax = lo - pad, hi + pad
        if k == "auroc":
            vmax = min(vmax, 1.0)
        for c, l in enumerate(MODELS):
            ax = axes[r, c]
            g = t9[t9.model == l]
            Z = np.array([[get(g, tr, t, k) for t in CAMS] for tr in trains])
            D = np.array([[get(g, tr, t, "d_" + k) for t in CAMS] for tr in trains])
            DL = np.array([[get(g, tr, t, "d_" + k + "_lo") for t in CAMS] for tr in trains])
            DH = np.array([[get(g, tr, t, "d_" + k + "_hi") for t in CAMS] for tr in trains])
            im = ax.imshow(Z, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            for i in range(len(trains)):
                for j in range(len(CAMS)):
                    frac = (Z[i, j] - vmin) / (vmax - vmin + 1e-12)
                    dark = (frac > 0.5) if cmap == "viridis_r" else (frac < 0.5)
                    col = "white" if dark else "black"
                    isw = (trains[i], CAMS[j]) in within
                    star = "" if (isw or not (DL[i, j] > 0 or DH[i, j] < 0)) else "*"
                    txt = f"{Z[i, j]:.3f}" + ("" if isw else f"\n({D[i, j]:+.3f}){star}")
                    ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=8, fontweight="bold" if isw else "normal")
            ax.set_xticks(range(len(CAMS))); ax.set_xticklabels(CAMS)
            ax.set_yticks(range(len(trains))); ax.set_yticklabels(ylabels if c == 0 else [])
            if r == 0:
                ax.set_title(l, fontsize=9)
            if r == 1:
                ax.set_xlabel("Test camera")
            if c == 0:
                ax.set_ylabel(f"{ttl}\nTraining set")
        fig.colorbar(im, ax=axes[r, :].tolist(), shrink=0.8, pad=0.01)
    import textwrap
    fig.text(0.5, -0.07, "\n".join(textwrap.wrap(note, 150)), ha="center", va="top", fontsize=7)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
