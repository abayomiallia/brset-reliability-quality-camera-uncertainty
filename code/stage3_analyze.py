"""stage3_analyze.py - Stage 3, E3.1, E3.2 and E3.6: transform effects on discrimination, calibration and confidence.

Reads the FINAL float32 test predictions of the referable-DR runs (main split):
    <runs>/dr_<arch>_<prep>_s<seed>/preds_test.csv  and  thr.json (validation-fixed 90%-sensitivity threshold)
for the two Stage 3 architectures (stage3_selection.json), the four inputs (rgb = Stage 1 seeds 0 to 2; clahe, green,
vessel = Stage 3) and seeds 0 to 2. No model is run.

Groups: all images; high / low quality; Canon / Nikon; and the four quality x camera cells.
  high quality = none of the four flags unsatisfactory; low quality = at least one (data.py). Camera is a proxy for centre.
Metrics (same definitions as Stage 2): AUROC, AUPRC, sensitivity and specificity at the per-seed validation-fixed
  90%-sensitivity threshold, Brier, ECE (equal-mass 10 bins, primary; equal-width 10 bins), mean confidence
  = max(p, 1-p), accuracy at p >= 0.5, overconfidence gap = mean confidence - accuracy.
Bootstrap: patients resampled with replacement (2000 replicates), the SAME resample for every architecture, transform,
  seed and group, so differences from RGB are paired; every metric is averaged over the seeds inside a replicate;
  95% percentile CI. Seed SD is computed on the full test set.
Differences from RGB: two-sided bootstrap p-value, Holm-corrected over the 3 transforms within each
  (architecture, group, metric). CIs and p-values for single groups are NOT adjusted across groups (exploratory).
Groups with fewer than 30 positives are DESCRIPTIVE ONLY for AUROC, AUPRC and sensitivity (protocol rule): flagged in
  the CSV, no CI shown in the printout and no bar error line in the figure.

Writes to --out:
    stage3_table12_cells.csv        every (architecture, transform, group, metric): estimate, CI, seed SD, n_img, n_pat, n_pos
    stage3_table12_delta.csv        change from RGB with paired CI, raw and Holm p
    stage3_bootstrap.npz            replicates (for later tables and figures)
    stage3_figure11.png/pdf         grouped bars of change in AUROC and ECE from RGB with CIs (all, high, low quality)

    !"{sys.executable}" stage3_analyze.py --runs C:/brset_runs --out C:/brset_runs/stage2
    (--n_boot 100 for a quick test; --seeds 0 for a first look at partial results)
"""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metrics as M
from stage2_quality import KEYS, MIN_POS, RANKED, metric_vec, seed_mean

PREPS = ["rgb", "clahe", "green", "vessel"]
TRANSFORMS = PREPS[1:]
NAMES = {"efficientnet_b3": "EfficientNet-B3", "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
         "vit_base_patch16_224": "ViT-B/16"}
COL = {"clahe": "#E69F00", "green": "#009E73", "vessel": "#CC79A7"}
GROUPS = ["all", "high quality", "low quality", "Canon", "Nikon",
          "high quality, Canon", "high quality, Nikon", "low quality, Canon", "low quality, Nikon"]
PRINT_GROUPS = ["all", "high quality", "low quality", "Canon", "Nikon"]
PRINT_METRICS = ["auroc", "ece", "mean_conf"]

warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 100})


def load_cells(runs, tags, seeds):
    cells, ref, missing = {}, None, []
    for tag in tags:
        for prep in PREPS:
            Ps, Ts = [], []
            for s in seeds:
                d = Path(runs) / f"dr_{tag}_{prep}_s{s}"
                if not (d / "preds_test.csv").exists() or not (d / "thr.json").exists():
                    missing.append(d.name); continue
                te = pd.read_csv(d / "preds_test.csv")
                if ref is None:
                    ref = te
                assert (te["image_id"].values == ref["image_id"].values).all(), f"image order differs in {d}"
                assert (te["y_0"].values == ref["y_0"].values).all(), f"labels differ in {d}"
                Ps.append(M.sigmoid(te["logit_0"].values)); Ts.append(json.load(open(d / "thr.json"))["sens90"])
            if len(Ps) == len(seeds):
                cells[(tag, prep)] = (np.array(Ps), Ts)
    if missing:
        raise SystemExit("missing runs (not finished yet?):\n  " + "\n  ".join(missing))
    return ref, cells


def make_masks(ref):
    lq = ref["low_quality"].values == 1
    cam = ref["camera_name"].astype(str).str.strip().str.split().str[0].str.capitalize().values
    assert set(cam) == {"Canon", "Nikon"}, f"unexpected cameras {set(cam)}"
    c, n = cam == "Canon", cam == "Nikon"
    return {"all": np.ones(len(ref), bool), "high quality": ~lq, "low quality": lq, "Canon": c, "Nikon": n,
            "high quality, Canon": ~lq & c, "high quality, Nikon": ~lq & n,
            "low quality, Canon": lq & c, "low quality, Nikon": lq & n}


def bootstrap(ref, cells, masks, n_boot, seed):
    y = ref["y_0"].values.astype(int)
    by_pat = list(ref.groupby("patient_id").indices.values())
    rng = np.random.default_rng(seed)
    rep = {k: {g: np.full((n_boot, len(KEYS)), np.nan) for g in GROUPS} for k in cells}
    for b in range(n_boot):
        idx = np.concatenate([by_pat[i] for i in rng.integers(0, len(by_pat), len(by_pat))])
        yb = y[idx]
        mb = {g: masks[g][idx] for g in GROUPS}
        for k, (P, T) in cells.items():
            Pb = P[:, idx]
            for g in GROUPS:
                rep[k][g][b] = seed_mean(yb[mb[g]], Pb[:, mb[g]], T)
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{n_boot}", flush=True)
    return rep


def pval(d):
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return np.nan
    return min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))


def one(dd, tag, prep, g, key):
    """one row of the delta table (note: DataFrame has a .transform method, so columns are read with brackets)"""
    m = (dd["architecture"] == NAMES[tag]) & (dd["transform"] == prep) & (dd["group"] == g) & (dd["metric"] == key)
    return dd[m].iloc[0]


def fmt(v, lo, hi, nd=3, desc=False):
    if np.isnan(v):
        return "n/a"
    return f"{v:.{nd}f} (descriptive)" if desc or np.isnan(lo) else f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def figure11(dd, N, tags, out):
    """Grouped bars of the change from RGB in AUROC and ECE (all, high quality, low quality)."""
    show = ["all", "high quality", "low quality"]
    fig, ax = plt.subplots(len(show), 2, figsize=(8.6, 2.7 * len(show)), squeeze=False)
    for ci_, (key, lab) in enumerate([("auroc", "Change in AUROC from RGB"), ("ece", "Change in ECE from RGB")]):
        for ri, g in enumerate(show):
            A = ax[ri, ci_]
            for ti, tag in enumerate(tags):
                for pi, prep in enumerate(TRANSFORMS):
                    r = one(dd, tag, prep, g, key)
                    x = ti + (pi - 1) * 0.26
                    desc = bool(r["descriptive_only"])
                    A.bar(x, r["delta"], 0.24, color=COL[prep], hatch="//" if desc else None,
                          edgecolor="white" if not desc else "0.3", label=prep if (ti == 0 and ri == 0 and ci_ == 0) else None)
                    if not desc and np.isfinite(r["ci_lo"]):
                        A.plot([x, x], [r["ci_lo"], r["ci_hi"]], color="0.15", lw=1.1)
            A.axhline(0, color="0.3", lw=0.7)
            A.set_xticks(range(len(tags))); A.set_xticklabels([NAMES[t] for t in tags])
            A.set_title(f"{lab}\n{g} (n = {N[g]['n_img']}, positives = {N[g]['n_pos']})", fontsize=8.5)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.018))
    fig.text(0.01, 0.004, "Bars: mean over seeds; lines: 95% patient-level CI (unadjusted). Hatched: fewer than 30 positives, descriptive only.",
             fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage3_figure11.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=".")
    ap.add_argument("--sel", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figure_only", action="store_true",
                    help="redraw Figure 11 from the saved stage3_table12_delta.csv and stage3_table12_cells.csv (no bootstrap)")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(a.sel or out / "stage3_selection.json"))
    tags = [sel["selected_cnn"], sel["vit"]]
    if a.figure_only:
        dd = pd.read_csv(out / "stage3_table12_delta.csv")
        cc = pd.read_csv(out / "stage3_table12_cells.csv").drop_duplicates("group").set_index("group")
        N = {g: dict(n_img=int(r["n_img"]), n_pos=int(r["n_pos"])) for g, r in cc.iterrows()}
        figure11(dd, N, tags, out)
        print("redrew stage3_figure11.png/pdf from the saved tables")
        return
    ref, cells = load_cells(runs, tags, a.seeds)
    masks = make_masks(ref)
    y = ref["y_0"].values.astype(int)
    N = {g: dict(n_img=int(m.sum()), n_pat=int(ref["patient_id"][m].nunique()), n_pos=int(y[m].sum())) for g, m in masks.items()}
    print(f"{len(ref)} test images, {ref['patient_id'].nunique()} patients; architectures {[NAMES[t] for t in tags]}; "
          f"seeds {a.seeds}; {a.n_boot} bootstrap replicates")
    for g in GROUPS:
        print(f"  {g:22s} images {N[g]['n_img']:5d}  patients {N[g]['n_pat']:5d}  positives {N[g]['n_pos']:4d}"
              + ("   (descriptive only for AUROC, AUPRC, sensitivity)" if N[g]["n_pos"] < MIN_POS else ""))

    point, sd = {}, {}
    for k, (P, T) in cells.items():
        for g, m in masks.items():
            per = np.array([metric_vec(y[m], p[m], t) for p, t in zip(P, T)])
            point[(k, g)] = np.nanmean(per, axis=0)
            sd[(k, g)] = np.nanstd(per, axis=0, ddof=1) if len(per) > 1 else np.full(len(KEYS), np.nan)
    rep = bootstrap(ref, cells, masks, a.n_boot, a.seed)

    rows = []
    for (tag, prep) in cells:
        for g in GROUPS:
            for j, key in enumerate(KEYS):
                lo, hi = np.nanpercentile(rep[(tag, prep)][g][:, j], [2.5, 97.5]) \
                    if np.isfinite(rep[(tag, prep)][g][:, j]).any() else (np.nan, np.nan)
                rows.append(dict(architecture=NAMES[tag], transform=prep, group=g, metric=key,
                                 estimate=point[((tag, prep), g)][j], ci_lo=lo, ci_hi=hi, seed_sd=sd[((tag, prep), g)][j],
                                 descriptive_only=bool(key in RANKED and N[g]["n_pos"] < MIN_POS), **N[g]))
    cell_df = pd.DataFrame(rows)
    cell_df.to_csv(out / "stage3_table12_cells.csv", index=False)

    drows = []
    for tag in tags:
        for g in GROUPS:
            for j, key in enumerate(KEYS):
                tmp = []
                for prep in TRANSFORMS:
                    d = rep[(tag, prep)][g][:, j] - rep[(tag, "rgb")][g][:, j]
                    fin = np.isfinite(d)
                    lo, hi = np.nanpercentile(d, [2.5, 97.5]) if fin.any() else (np.nan, np.nan)
                    tmp.append(dict(architecture=NAMES[tag], transform=prep, group=g, metric=key,
                                    delta=point[((tag, prep), g)][j] - point[((tag, "rgb"), g)][j], ci_lo=lo, ci_hi=hi,
                                    p_raw=pval(d), n_valid_replicates=int(fin.sum()),
                                    descriptive_only=bool(key in RANKED and N[g]["n_pos"] < MIN_POS), n_pos=N[g]["n_pos"]))
                ok = [i for i, r in enumerate(tmp) if not np.isnan(r["p_raw"])]
                if ok:
                    adj = M.holm([tmp[i]["p_raw"] for i in ok])
                    for i, q in zip(ok, adj):
                        tmp[i]["p_holm"] = float(q)
                drows += tmp
    dd = pd.DataFrame(drows)
    dd.to_csv(out / "stage3_table12_delta.csv", index=False)
    np.savez(out / "stage3_bootstrap.npz", keys=np.array(KEYS), groups=np.array(GROUPS),
             **{f"{t}|{p}|{g}": rep[(t, p)][g] for (t, p) in cells for g in GROUPS})

    # ---- printout
    print("\nChange from RGB (transform minus RGB), mean over seeds [95% patient-level CI]; Holm p over the 3 transforms")
    print("  AUROC differences are descriptive only where the group has fewer than 30 positives")
    for tag in tags:
        for g in PRINT_GROUPS:
            for key in PRINT_METRICS:
                nd = 4 if key in ("ece", "brier") else 3
                print(f"\n{NAMES[tag]} | {g} | {key}  (RGB: "
                      f"{fmt(point[((tag, 'rgb'), g)][KEYS.index(key)], *np.nanpercentile(rep[(tag, 'rgb')][g][:, KEYS.index(key)], [2.5, 97.5]), nd=nd, desc=key in RANKED and N[g]['n_pos'] < MIN_POS)})")
                for prep in TRANSFORMS:
                    r = one(dd, tag, prep, g, key)
                    desc = bool(r.descriptive_only)
                    ph = r.get("p_holm", np.nan)
                    print(f"   {prep:7s} {fmt(r.delta, r.ci_lo, r.ci_hi, nd, desc)}   p_Holm = "
                          + ("n/a" if desc or np.isnan(ph) else f"{ph:.3f}"))

    figure11(dd, N, tags, out)
    print("\nsaved: stage3_table12_cells.csv, stage3_table12_delta.csv, stage3_bootstrap.npz, stage3_figure11.png/pdf")


if __name__ == "__main__":
    main()
