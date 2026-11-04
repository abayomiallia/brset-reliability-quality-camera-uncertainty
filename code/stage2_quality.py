"""stage2_quality.py - Stage 2, E2.1 to E2.3: quality-stratified performance, confidence and adjusted quality gaps.

Reads the saved FINAL float32 test predictions of the referable-DR runs (4 architectures x 5 seeds, main split):
    <runs>/dr_<arch>_rgb_s<seed>/preds_test.csv  and  thr.json (validation-fixed 90%-sensitivity threshold)
No model is run. Writes to --out:
    stage2_table5_by_quality.csv        E2.1/E2.2 metrics for all / high-quality / low-quality images (numeric, with CIs)
    stage2_table6_gaps.csv              low minus high gaps: raw, and adjusted for camera mix, prevalence, or both (E2.3)
    stage2_table7_by_flag.csv           each unsatisfactory flag (focus, illumination, image field, artifacts) vs high quality
    stage2_figure6_reliability.png/pdf  reliability diagrams by quality (E2.2)
    stage2_figure7_confidence.png/pdf   confidence histograms by quality and correctness (E2.2)

Definitions
  high quality = none of the four flags unsatisfactory; low quality = at least one flag unsatisfactory (data.py).
  Operating point: per-seed validation-fixed 90%-sensitivity threshold (sensitivity, specificity).
  Confidence = max(p, 1-p); accuracy = share correct at p >= 0.5; overconfidence gap = mean confidence - accuracy
  (so that confidence and correctness refer to the same decision rule). ECE: equal-mass 10 bins (positive class)
  and equal-width 10 bins. Brier = mean squared error of p.
  Bootstrap: patients resampled with replacement (same resample for every model, seed and group, so differences are
  paired); each metric is averaged over the 5 seeds inside a replicate; 95% percentile CI; seed SD on the full set.
  Replicates in which a group has no positives (or no negatives) give no AUROC/AUPRC/sensitivity and are skipped.
  Groups with fewer than 30 positives are DESCRIPTIVE ONLY for AUROC, AUPRC and sensitivity (protocol rule E0.3):
  their CIs are withheld in the formatted printout (the CSV keeps them, flagged).
  Adjusted gaps (E2.3): the low-quality images are reweighted so that their camera mix, their referable-DR
  prevalence, or both match the high-quality images (inverse-probability weights = P_high(cell) / P_low(cell),
  recomputed inside every bootstrap replicate); the adjusted low-quality metric is then compared with the
  unweighted high-quality metric. The weights use the label, which is legitimate for describing a gap
  (the aim is to separate quality from case mix) but means the adjusted values are NOT deployable estimates.

    !"{sys.executable}" stage2_quality.py --runs C:/brset_runs --out C:/brset_runs/stage2
    (--n_boot 100 for a quick test; about 20 minutes with 2000)
"""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import average_precision_score, roc_auc_score

import metrics as M

MODELS = {"ResNet-50": "resnet50", "DenseNet-121": "densenet121",
          "EfficientNet-B3": "efficientnet_b3", "ViT-B/16": "vit_base_patch16_224"}
COL = {"ResNet-50": "#0072B2", "DenseNet-121": "#E69F00", "EfficientNet-B3": "#009E73", "ViT-B/16": "#CC79A7"}
SEEDS = range(5)
KEYS = ["auroc", "auprc", "sens", "spec", "brier", "ece", "ece_width", "mean_conf", "acc", "gap"]
RANKED = {"auroc", "auprc", "sens"}                  # need enough positives
FLAGS = {"focus": "lq_focus", "illumination": "lq_illum", "image field": "lq_field", "artifacts": "lq_artifact"}
MIN_POS = 30

warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 100})


# ------------------------------------------------------------------ metrics
def ece_w(y, p, w, equal_mass=True, n_bins=10):
    if equal_mass:
        o = np.argsort(p, kind="stable"); y, p, w = y[o], p[o], w[o]
        idx = np.minimum(((np.cumsum(w) - w / 2) / w.sum() * n_bins).astype(int), n_bins - 1)
    else:
        idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1]), 0, n_bins - 1)
    sw = np.bincount(idx, w, n_bins); sy = np.bincount(idx, w * y, n_bins); sp = np.bincount(idx, w * p, n_bins)
    m = sw > 0
    return float(np.sum(sw[m] / w.sum() * np.abs(sy[m] / sw[m] - sp[m] / sw[m])))


def metric_vec(y, p, thr, w=None):
    """KEYS-ordered vector. w=None: unweighted (ECE equal-mass identical to metrics.ece_binary, as in Table 3)."""
    nan = np.full(len(KEYS), np.nan)
    if len(y) == 0:
        return nan
    ww = np.ones(len(y)) if w is None else w
    if ww.sum() <= 0:
        return nan
    pos, neg = (y == 1).sum(), (y == 0).sum()
    pred = p >= thr
    out = dict.fromkeys(KEYS, np.nan)
    if pos and neg:
        out["auroc"] = roc_auc_score(y, p, sample_weight=w)
        out["auprc"] = average_precision_score(y, p, sample_weight=w)
    if pos:
        out["sens"] = (ww * (pred & (y == 1))).sum() / (ww * (y == 1)).sum()
    if neg:
        out["spec"] = (ww * (~pred & (y == 0))).sum() / (ww * (y == 0)).sum()
    out["brier"] = float((ww * (p - y) ** 2).sum() / ww.sum())
    out["ece"] = M.ece_binary(y, p) if w is None else ece_w(y, p, ww, True)
    out["ece_width"] = ece_w(y, p, ww, False)
    conf = np.maximum(p, 1 - p)
    out["mean_conf"] = float((ww * conf).sum() / ww.sum())
    out["acc"] = float((ww * ((p >= 0.5) == (y == 1))).sum() / ww.sum())
    out["gap"] = out["mean_conf"] - out["acc"]
    return np.array([out[k] for k in KEYS])


def seed_mean(y, Ps, Ts, w=None):
    return np.nanmean([metric_vec(y, p, t, w) for p, t in zip(Ps, Ts)], axis=0) if len(y) else np.full(len(KEYS), np.nan)


def adj_weights(y, cam, hi, lo, by):
    """Weights for the low-quality images so that their (camera | prevalence | both) mix matches the high-quality one."""
    key = {"camera": cam, "prevalence": y, "both": cam * 2 + y}[by]
    k = key.max() + 1
    p_hi = np.bincount(key[hi], minlength=k) / max(hi.sum(), 1)
    p_lo = np.bincount(key[lo], minlength=k) / max(lo.sum(), 1)
    ratio = np.where(p_lo > 0, p_hi / np.where(p_lo > 0, p_lo, 1), 0.0)
    w = np.where(lo, ratio[key], 0.0)
    w = w[lo]
    return w / w.mean() if w.mean() > 0 else w


def kish(w):
    return float(w.sum() ** 2 / (w ** 2).sum()) if (w ** 2).sum() > 0 else np.nan


def clopper(k, n, a=0.05):
    if n == 0:
        return np.nan, np.nan
    return (0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)), (1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k))


# ------------------------------------------------------------------ data
def load(runs):
    data, ref = {}, None
    for label, arch in MODELS.items():
        Ps, Ts = [], []
        for s in SEEDS:
            d = Path(runs) / f"dr_{arch}_rgb_s{s}"
            te = pd.read_csv(d / "preds_test.csv")
            if ref is None:
                ref = te
            assert (te["image_id"].values == ref["image_id"].values).all(), f"image order differs in {d}"
            Ps.append(M.sigmoid(te["logit_0"].values)); Ts.append(json.load(open(d / "thr.json"))["sens90"])
        data[label] = (np.array(Ps), Ts)
    return ref, data


def groups_of(ref):
    lq = ref["low_quality"].values == 1
    g = {"all": np.ones(len(ref), bool), "high quality": ~lq, "low quality": lq}
    for name, col in FLAGS.items():
        g[f"flag: {name}"] = ref[col].values == 1
    return g


# ------------------------------------------------------------------ bootstrap
def bootstrap(ref, data, masks, n_boot, seed):
    y = ref["y_0"].values.astype(int)
    cam = pd.factorize(ref["camera_name"].astype(str).str.strip())[0]
    by_pat = list(ref.groupby("patient_id").indices.values())
    rng = np.random.default_rng(seed)
    gnames = list(masks)
    adj = ["camera", "prevalence", "both"]
    rep = {m: {g: np.full((n_boot, len(KEYS)), np.nan) for g in gnames + [f"low adjusted: {a}" for a in adj]} for m in data}
    ess = {a: [] for a in adj}
    for b in range(n_boot):
        idx = np.concatenate([by_pat[i] for i in rng.integers(0, len(by_pat), len(by_pat))])
        yb, cb = y[idx], cam[idx]
        mb = {g: masks[g][idx] for g in gnames}
        w = {a: adj_weights(yb, cb, mb["high quality"], mb["low quality"], a) for a in adj}
        for a in adj:
            ess[a].append(kish(w[a]))
        for m, (P, T) in data.items():
            Pb = P[:, idx]
            for g in gnames:
                rep[m][g][b] = seed_mean(yb[mb[g]], Pb[:, mb[g]], T)
            lo = mb["low quality"]
            for a in adj:
                rep[m][f"low adjusted: {a}"][b] = seed_mean(yb[lo], Pb[:, lo], T, w[a])
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{n_boot}", flush=True)
    return rep, {a: float(np.nanmean(v)) for a, v in ess.items()}


# ------------------------------------------------------------------ figures
def reliability(ref, data, masks, out):
    y = ref["y_0"].values.astype(int)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6))
    for ax, (m, (P, T)) in zip(axes.ravel(), data.items()):
        for g, nb, c, mk in (("high quality", 10, "#0072B2", "o"), ("low quality", 5, "#D55E00", "s")):
            xs, ys = [], []
            for p in P:
                o = np.argsort(p[masks[g]], kind="stable")
                pp, yy = p[masks[g]][o], y[masks[g]][o]
                bins = np.array_split(np.arange(len(pp)), nb)
                xs.append([pp[b].mean() for b in bins]); ys.append([yy[b].mean() for b in bins])
            xs, ys = np.mean(xs, 0), np.mean(ys, 0)
            ax.plot(xs, ys, mk + ("-" if g == "high quality" else ""), color=c, ms=4 if g == "high quality" else 5,
                    lw=1.1, label=f"{g} ({nb} bins)")
        ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8)
        ax.set_xscale("symlog", linthresh=1e-3); ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 1e-3, 1e-2, 0.1, 1]); ax.set_xticklabels(["0", "0.001", "0.01", "0.1", "1"])
        ax.set_yticks([0, 1e-3, 1e-2, 0.1, 1]); ax.set_yticklabels(["0", "0.001", "0.01", "0.1", "1"])
        ax.set_title(m)
        ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed referable-DR fraction")
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper left")
    for ax, t in zip(axes.ravel(), "abcd"):
        ax.text(-0.18, 1.06, t, transform=ax.transAxes, fontsize=11, fontweight="bold")
    npos = int(y[masks["low quality"]].sum())
    fig.text(0.5, -0.01, f"Equal-mass bins (10 high quality; 5 low quality, shown as points only because the group has just {npos} "
             "positives in total), bin positions averaged over 5 seeds; symlog axes.", ha="center", fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage2_figure6_reliability.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def conf_hist(ref, data, masks, out, model):
    y = ref["y_0"].values.astype(int)
    P, _ = data[model]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    edges = np.linspace(0.5, 1.0, 26)
    for ax, g, t in zip(axes, ("high quality", "low quality"), "ab"):
        m = masks[g]
        conf = np.concatenate([np.maximum(p[m], 1 - p[m]) for p in P])
        ok = np.concatenate([((p[m] >= 0.5) == (y[m] == 1)) for p in P])
        ax.hist(conf[ok], bins=edges, histtype="stepfilled", alpha=0.55, color="#009E73", label="correct")
        ax.hist(conf[~ok], bins=edges, histtype="stepfilled", alpha=0.75, color="#D55E00", label="incorrect")
        ax.set_yscale("log"); ax.set_xlabel("Confidence max(p, 1 - p)")
        ax.set_title(f"{g} (n = {int(m.sum()):,} images x 5 seeds)", fontsize=9)
        ax.text(-0.12, 1.06, t, transform=ax.transAxes, fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Predictions (log scale)"); axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.5, -0.04, f"{model}; correctness at p >= 0.5; predictions pooled over 5 seeds.", ha="center", fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage2_figure7_confidence.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main
def fmt(v, lo, hi, nd=3):
    return "n/a" if not np.isfinite(v) else f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def pct(a):
    a = a[np.isfinite(a)]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="stage2")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig_model", default="ResNet-50")
    ap.add_argument("--figs_only", action="store_true", help="redraw Figures 6 and 7 only (seconds, no bootstrap)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ref, data = load(a.runs)
    masks = groups_of(ref)
    y = ref["y_0"].values.astype(int)
    print(f"{len(ref)} test images, {ref.patient_id.nunique()} patients")
    if a.figs_only:
        reliability(ref, data, masks, out); conf_hist(ref, data, masks, out, a.fig_model)
        print("redrew figure 6 and figure 7 in", out)
        return
    info = {g: dict(images=int(m.sum()), patients=int(ref.patient_id[m].nunique()), positives=int(y[m].sum()))
            for g, m in masks.items()}
    print(pd.DataFrame(info).T.to_string())

    # point estimates (mean over seeds on the full test set) and seed SD
    point, sd = {}, {}
    for m, (P, T) in data.items():
        for g, mk in masks.items():
            per = np.array([metric_vec(y[mk], p[mk], t) for p, t in zip(P, T)])
            point[(m, g)] = np.nanmean(per, 0); sd[(m, g)] = np.nanstd(per, 0, ddof=1)
    # point estimates of the adjusted low-quality groups
    cam = pd.factorize(ref["camera_name"].astype(str).str.strip())[0]
    adj = ["camera", "prevalence", "both"]
    w0 = {k: adj_weights(y, cam, masks["high quality"], masks["low quality"], k) for k in adj}
    print("\neffective sample size of the reweighted low-quality group (of "
          f"{info['low quality']['images']} images): " + ", ".join(f"{k} {kish(v):.0f}" for k, v in w0.items()))
    for m, (P, T) in data.items():
        for k in adj:
            lo = masks["low quality"]
            point[(m, f"low adjusted: {k}")] = seed_mean(y[lo], P[:, lo], T, w0[k])
            sd[(m, f"low adjusted: {k}")] = np.full(len(KEYS), np.nan)

    rep, ess = bootstrap(ref, data, masks, a.n_boot, a.seed)
    print("mean effective sample size over bootstrap replicates:", {k: round(v) for k, v in ess.items()})

    # ---- Table 5 (all / high / low) and Table 7 (flags), numeric
    rows = []
    for m in data:
        for g in list(masks):
            for j, k in enumerate(KEYS):
                lo_, hi_ = pct(rep[m][g][:, j])
                desc = info[g]["positives"] < MIN_POS and k in RANKED
                rows.append(dict(model=m, group=g, metric=k, estimate=point[(m, g)][j], ci_lo=lo_, ci_hi=hi_,
                                 seed_sd=sd[(m, g)][j], descriptive_only=desc,
                                 skipped_pct=100 * np.isnan(rep[m][g][:, j]).mean(), **info[g]))
    long = pd.DataFrame(rows)
    long[long.group.isin(["all", "high quality", "low quality"])].to_csv(out / "stage2_table5_by_quality.csv", index=False)
    long[long.group.str.startswith("flag")].to_csv(out / "stage2_table7_by_flag.csv", index=False)

    # ---- Table 6: gaps low minus high (and each flag minus high)
    grows = []
    for m in data:
        hi_rep = rep[m]["high quality"]; hi_pt = point[(m, "high quality")]
        for g in ["low quality", "low adjusted: camera", "low adjusted: prevalence", "low adjusted: both"] + \
                 [f"flag: {f}" for f in FLAGS]:
            for j, k in enumerate(KEYS):
                d = rep[m][g][:, j] - hi_rep[:, j]
                lo_, hi_ = pct(d)
                base = "low quality" if g.startswith("low adjusted") else g
                desc = info[base]["positives"] < MIN_POS and k in RANKED
                grows.append(dict(model=m, comparison=f"{g} minus high quality", metric=k,
                                  gap=point[(m, g)][j] - hi_pt[j], ci_lo=lo_, ci_hi=hi_, descriptive_only=desc,
                                  skipped_pct=100 * np.isnan(d).mean()))
    gaps = pd.DataFrame(grows)
    gaps.to_csv(out / "stage2_table6_gaps.csv", index=False)

    # ---- printouts
    show = ["auroc", "auprc", "sens", "spec", "brier", "ece", "mean_conf", "gap"]
    print("\nTable 5. Mean over 5 seeds [95% patient-level CI]; n/a = fewer than 30 positives (descriptive only)")
    for k in show:
        print(f"\n{k}")
        t = {}
        for m in data:
            r = {}
            for g in ("all", "high quality", "low quality"):
                s = long[(long.model == m) & (long.group == g) & (long.metric == k)].iloc[0]
                nd = 4 if k in ("brier", "ece", "gap") else 3
                r[g] = fmt(s.estimate, np.nan if s.descriptive_only else s.ci_lo,
                           np.nan if s.descriptive_only else s.ci_hi, nd) if not s.descriptive_only \
                    else f"{s.estimate:.{nd}f} (descriptive)"
            t[m] = r
        print(pd.DataFrame(t).T.to_string())
    print("\nTable 6. Low minus high quality: raw and adjusted gaps (mean over 5 seeds, 95% CI)")
    for k in ("auroc", "auprc", "sens", "brier", "ece", "mean_conf", "gap"):
        print(f"\n{k}")
        t = {}
        for m in data:
            r = {}
            for c in ["low quality", "low adjusted: camera", "low adjusted: prevalence", "low adjusted: both"]:
                s = gaps[(gaps.model == m) & (gaps.comparison == f"{c} minus high quality") & (gaps.metric == k)].iloc[0]
                nd = 4 if k in ("brier", "ece", "gap") else 3
                r[c.replace("low ", "")] = f"{s.gap:+.{nd}f} (descriptive)" if s.descriptive_only else \
                    f"{s.gap:+.{nd}f} [{s.ci_lo:+.{nd}f}, {s.ci_hi:+.{nd}f}]"
            t[m] = r
        print(pd.DataFrame(t).T.to_string())
    print("\nTable 7. Flags (test images with the flag unsatisfactory), point estimates, ResNet-50")
    f7 = long[(long.model == "ResNet-50") & long.group.str.startswith("flag") & long.metric.isin(show)]
    print(f7.pivot(index="group", columns="metric", values="estimate")[show].round(3).to_string())
    print(pd.DataFrame({g: info[g] for g in masks if g.startswith("flag")}).T.to_string())

    reliability(ref, data, masks, out)
    conf_hist(ref, data, masks, out, a.fig_model)
    print("\nsaved tables 5 to 7 (csv), figure 6 and figure 7 in", out)


if __name__ == "__main__":
    main()
