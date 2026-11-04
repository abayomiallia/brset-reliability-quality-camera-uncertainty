"""stage2_degrade.py - Stage 2, E2.4: synthetic degradation dose-response (Table 11, Figure 8) and comparison with the native gap.

Design (fixed BEFORE any model is run; do not change after seeing results)
  Images   : the high-quality TEST images only (no flag unsatisfactory; 2,139 images, 132 referable-DR positives).
  Models   : the 20 saved referable-DR checkpoints (4 architectures x 5 seeds), unchanged, no retraining, no recalibration.
             Operating point = each run's validation-fixed 90%-sensitivity threshold (thr.json), kept fixed.
  Where    : degradations are applied to the cached 384 px RGB image (after the standard crop and resize), then the
             usual normalisation; float32 inference (same pipeline as the saved clean predictions).
  Types and 5 severities each (parameters fixed here):
    blur         Gaussian blur, sigma = 1, 2, 3, 5, 8 pixels (at 384 px)
    illumination darkening + uneven lighting together: gamma = 1.2, 1.5, 1.8, 2.2, 2.6 applied to intensities in [0,1]
                 (img ** gamma) and a radial vignette, factor 1 - v * (r / R)^2 with v = 0.15, 0.30, 0.45, 0.60, 0.75
                 (r = distance from the image centre, R = half the image width)
    noise        additive Gaussian noise inside the field of view, sigma = 5, 10, 20, 30, 40 grey levels (0 to 255),
                 clipped to 0..255; the noise for image i and severity k is generated from a fixed seed (identical for
                 every model and seed, so comparisons are paired)
  Analysis : same patient-level paired bootstrap as Tables 3 and 5 (resamples patients; metrics averaged over the 5
             seeds inside each replicate); differences from the clean images are paired. Dose-response slope =
             least-squares slope of the metric against severity 0 (clean) to 5 per replicate.
  Native comparison: the native low-minus-high gap from stage2_table6_gaps.csv is compared with the range of synthetic gaps.

Steps (each can be run separately):
  1. preview only, no model:  stage2_degrade.py --examples_only      -> e24_examples.png, e24_grid_fixed.json
  2. inference (GPU, resumable) + analysis: stage2_degrade.py        -> e24_logits/*.npy, tables, Figure 8
  3. analysis only (after step 2): add --analysis_only

    !"{sys.executable}" stage2_degrade.py --runs C:/brset_runs --out C:/brset_runs/stage2 --examples_only
    !"{sys.executable}" stage2_degrade.py --runs C:/brset_runs --out C:/brset_runs/stage2 --stage2 C:/brset_runs/stage2
"""
from __future__ import annotations
import argparse, json, os, time, warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import metrics as M
from stage2_quality import COL, KEYS, MODELS, SEEDS, ece_w

warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

GRID = {
    "blur": {"title": "Gaussian blur", "unit": "sigma (px)", "values": [1, 2, 3, 5, 8]},
    "illumination": {"title": "Illumination", "unit": "(gamma, vignette)",
                     "values": [[1.2, 0.15], [1.5, 0.30], [1.8, 0.45], [2.2, 0.60], [2.6, 0.75]]},
    "noise": {"title": "Additive noise", "unit": "sigma (grey levels)", "values": [5, 10, 20, 30, 40]},
}
TYPES = list(GRID)
CONDS = [("clean", 0)] + [(t, k) for t in TYPES for k in range(1, 6)]


def cname(c):
    return "clean" if c[0] == "clean" else f"{c[0]}_{c[1]}"


def clabel(c):
    if c[0] == "clean":
        return "clean"
    v = GRID[c[0]]["values"][c[1] - 1]
    return f"{c[0]} {c[1]} ({v[0]}, {v[1]})" if c[0] == "illumination" else f"{c[0]} {c[1]} ({v})"


# ------------------------------------------------------------------ degradations
def degrade(img, kind, k, row):
    v = GRID[kind]["values"][k - 1]
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), float(v))
    if kind == "illumination":
        gamma, vig = v
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt((yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2) / (w / 2)
        f = (img.astype(np.float32) / 255.0) ** gamma * (1 - vig * np.clip(r, 0, 1.5) ** 2)[..., None]
        return np.clip(np.rint(f * 255), 0, 255).astype(np.uint8)
    if kind == "noise":
        rng = np.random.default_rng([int(row), int(k)])
        fov = (img.astype(np.int32).sum(2) > 30)[..., None]
        out = img.astype(np.float32) + rng.normal(0, float(v), img.shape).astype(np.float32) * fov
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    raise ValueError(kind)


# ------------------------------------------------------------------ data helpers
def hq_test_rows(a):
    """High-quality test images: image ids from the saved predictions, cache rows from the labels file order."""
    ref = pd.read_csv(Path(a.runs) / "dr_resnet50_rgb_s0" / "preds_test.csv")
    hq = ref[ref["low_quality"] == 0].reset_index(drop=True)
    lab = pd.read_csv(Path(a.root) / a.labels)
    lab.columns = [c.strip().lower() for c in lab.columns]
    pos = pd.Series(np.arange(len(lab)), index=lab["image_id"].values)
    rows = pos.loc[hq["image_id"].values].values
    return hq, rows


def examples(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump({"fixed_before_running": True, "grid": GRID}, open(out / "e24_grid_fixed.json", "w"), indent=2)
    hq, rows = hq_test_rows(a)
    x = np.load(a.cache, mmap_mode="r")
    j = int(a.example_index)
    img = np.asarray(x[rows[j]])
    fig, axes = plt.subplots(3, 6, figsize=(7.4, 3.9))
    for r, t in enumerate(TYPES):
        for c in range(6):
            ax = axes[r, c]
            ax.imshow(img if c == 0 else degrade(img, t, c, rows[j])); ax.axis("off")
            if c == 0:
                ax.set_title("clean", fontsize=7)
                ax.text(-0.08, 0.5, GRID[t]["title"], transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=8)
            else:
                v = GRID[t]["values"][c - 1]
                ax.set_title(f"{c}: " + (f"{v[0]}, {v[1]}" if t == "illumination" else f"{v}"), fontsize=7)
    fig.text(0.5, 0.0, f"Example: {hq.image_id.iloc[j]} (high-quality test image). Parameters: blur sigma (px); illumination "
             "(gamma, vignette strength); noise sigma (grey levels).", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "e24_examples.png", dpi=250, bbox_inches="tight"); plt.close(fig)
    print("saved e24_examples.png and e24_grid_fixed.json in", out)
    print("Check that severities 1 to 5 look like a mild-to-severe range. If you change any value, do it NOW,"
          " before running the models.")


# ------------------------------------------------------------------ inference (GPU)
def inference(a):
    import timm
    import torch
    from train import build_model
    out = Path(a.out) / "e24_logits"; out.mkdir(parents=True, exist_ok=True)
    hq, rows = hq_test_rows(a)
    dev = "cuda"
    models, names = [], []
    for label, arch in MODELS.items():
        for s in SEEDS:
            d = Path(a.runs) / f"dr_{arch}_rgb_s{s}"
            c = json.load(open(d / "config.json"))
            m = build_model(c["arch"], 1, c["size"], c["drop"], c["drop_path"], pretrained=False).to(dev)
            m.load_state_dict(torch.load(d / "best.pt", map_location=dev)); m.eval()
            dc = timm.data.resolve_data_config({}, model=m)
            mean = torch.tensor(dc["mean"], device=dev).view(1, 3, 1, 1)
            std = torch.tensor(dc["std"], device=dev).view(1, 3, 1, 1)
            models.append((m, mean, std)); names.append(f"{label}|{s}")
    print(f"loaded {len(models)} models")
    x = np.load(a.cache, mmap_mode="r")
    base = np.stack([np.asarray(x[r]) for r in rows])
    print(f"{len(base)} high-quality test images, array {base.nbytes / 1e9:.2f} GB")

    @torch.no_grad()
    def infer(model, mean, std, arr):
        res = []
        for i in range(0, len(arr), a.bs):
            xb = torch.from_numpy(arr[i:i + a.bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            res.append(model((xb - mean) / std).float().cpu())
        return torch.cat(res).numpy()[:, 0].astype(np.float64)

    t0 = time.time()
    for c in CONDS:
        f = out / f"{cname(c)}.npy"
        if f.exists():
            continue
        arr = base if c[0] == "clean" else np.stack([degrade(base[i], c[0], c[1], rows[i]) for i in range(len(base))])
        L = np.stack([infer(m, mu, sd, arr) for m, mu, sd in models])
        np.save(f, L)
        print(f"  {clabel(c)} done ({time.time() - t0:.0f}s)", flush=True)
        if c[0] == "clean":                                   # sanity check against the saved clean predictions
            worst = 0.0
            for (label, s), lg in zip([(l, s) for l in MODELS for s in SEEDS], L):
                te = pd.read_csv(Path(a.runs) / f"dr_{MODELS[label]}_rgb_s{s}" / "preds_test.csv").set_index("image_id")
                saved = te.loc[hq["image_id"].values, "logit_0"].values
                worst = max(worst, float(np.abs(saved - lg).max()))
            print(f"  check: largest |new clean logit - saved logit| over all 20 runs = {worst:.2e}")


# ------------------------------------------------------------------ fast metrics (exact, tie-aware)
def fast_auc(y, p):
    P = int(y.sum()); N = len(y) - P
    if P == 0 or N == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - P * (P + 1) / 2) / (P * N)


def fast_ap(y, p):
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-p, kind="stable"); ps, ys = p[o], y[o]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    tpd, fpd = tp[last], fp[last]
    prec, rec = tpd / (tpd + fpd), tpd / tp[-1]
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def fast_vec(y, p, thr):
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    pred = p >= thr
    o = dict.fromkeys(KEYS, np.nan)
    if pos and neg:
        o["auroc"], o["auprc"] = fast_auc(y, p), fast_ap(y, p)
    if pos:
        o["sens"] = (pred & (y == 1)).sum() / pos
    if neg:
        o["spec"] = (~pred & (y == 0)).sum() / neg
    o["brier"] = float(np.mean((p - y) ** 2))
    o["ece"] = M.ece_binary(y, p)
    o["ece_width"] = ece_w(y, p, np.ones(len(y)), False)
    conf = np.maximum(p, 1 - p)
    o["mean_conf"] = float(conf.mean())
    o["acc"] = float(((p >= 0.5) == (y == 1)).mean())
    o["gap"] = o["mean_conf"] - o["acc"]
    return np.array([o[k] for k in KEYS])


# ------------------------------------------------------------------ analysis
def pct(v):
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def analysis(a):
    out = Path(a.out)
    hq, _ = hq_test_rows(a)
    y = hq["y_0"].values.astype(int)
    pat = hq["patient_id"].values
    by_pat = list(pd.Series(np.arange(len(hq))).groupby(pat).apply(lambda s: s.values))
    mods = [(l, s) for l in MODELS for s in SEEDS]
    thr = np.array([json.load(open(Path(a.runs) / f"dr_{MODELS[l]}_rgb_s{s}" / "thr.json"))["sens90"] for l, s in mods])
    P = np.stack([M.sigmoid(np.load(out / "e24_logits" / f"{cname(c)}.npy")) for c in CONDS])      # cond x 20 x n
    nC, nM, K = len(CONDS), len(mods), len(KEYS)
    mi = {l: [i for i, (ll, _) in enumerate(mods) if ll == l] for l in MODELS}
    print(f"{len(y)} high-quality test images, {y.sum()} positives, {len(by_pat)} patients, {nC} conditions x {nM} runs")

    def vecs(idx):
        yy = y[idx]
        return np.array([[fast_vec(yy, P[c, m, idx], thr[m]) for m in range(nM)] for c in range(nC)])  # cond x run x K

    full = vecs(np.arange(len(y)))
    point = {l: full[:, mi[l]].mean(1) for l in MODELS}                  # cond x K
    sdv = {l: full[:, mi[l]].std(1, ddof=1) for l in MODELS}
    rng = np.random.default_rng(a.seed)
    rep = {l: np.zeros((a.n_boot, nC, K)) for l in MODELS}
    for b in range(a.n_boot):
        idx = np.concatenate([by_pat[i] for i in rng.integers(0, len(by_pat), len(by_pat))])
        v = vecs(idx)
        for l in MODELS:
            rep[l][b] = v[:, mi[l]].mean(1)
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)

    np.savez(out / "e24_bootstrap.npz", npos=int(y.sum()),
             **{f"rep_{i}": rep[l] for i, l in enumerate(MODELS)}, **{f"point_{i}": point[l] for i, l in enumerate(MODELS)})

    # ---- numeric table
    rows = []
    for l in MODELS:
        for ci, c in enumerate(CONDS):
            for j, k in enumerate(KEYS):
                lo, hi = pct(rep[l][:, ci, j]); d = rep[l][:, ci, j] - rep[l][:, 0, j]; dlo, dhi = pct(d)
                rows.append(dict(model=l, condition=cname(c), type=c[0], severity=c[1], parameter=json.dumps(GRID[c[0]]["values"][c[1] - 1]) if c[0] != "clean" else "",
                                 metric=k, estimate=point[l][ci, j], ci_lo=lo, ci_hi=hi, seed_sd=sdv[l][ci, j],
                                 diff_from_clean=point[l][ci, j] - point[l][0, j], diff_lo=dlo, diff_hi=dhi))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "e24_table11_numeric.csv", index=False)

    # ---- slopes
    srows = []
    x = np.arange(6) - 2.5
    for l in MODELS:
        for t in TYPES:
            idx = [0] + [CONDS.index((t, k)) for k in range(1, 6)]
            for j, k in enumerate(KEYS):
                slope = lambda Y: (Y * x).sum(-1) / (x ** 2).sum()
                pt = slope(point[l][idx, j]); lo, hi = pct(slope(rep[l][:, idx, j]))
                rho = spearmanr(np.arange(6), point[l][idx, j]).correlation
                srows.append(dict(model=l, type=t, metric=k, slope_per_step=pt, ci_lo=lo, ci_hi=hi, spearman_rho=rho))
    sl = pd.DataFrame(srows); sl.to_csv(out / "e24_slopes.csv", index=False)

    # ---- native comparison
    nat = {}
    p2 = Path(a.stage2) / "stage2_table6_gaps.csv" if a.stage2 else None
    if p2 is not None and p2.exists():
        g = pd.read_csv(p2); g = g[g.comparison == "low quality minus high quality"]
        nat = {(r.model, r.metric): (r.gap, r.ci_lo, r.ci_hi) for r in g.itertuples()}
    crow = []
    for l in MODELS:
        for k in ("auroc", "auprc", "sens", "ece", "mean_conf", "gap"):
            j = KEYS.index(k)
            d = point[l][1:, j] - point[l][0, j]
            n = nat.get((l, k), (np.nan,) * 3)
            crow.append(dict(model=l, metric=k, native_low_minus_high=n[0], native_lo=n[1], native_hi=n[2],
                             synthetic_min=d.min(), synthetic_max=d.max(),
                             native_inside_synthetic_range=bool(d.min() <= n[0] <= d.max()) if np.isfinite(n[0]) else None))
    cmp_ = pd.DataFrame(crow); cmp_.to_csv(out / "e24_native_vs_synthetic.csv", index=False)

    # ---- printouts
    labels = [clabel(c) for c in CONDS]
    for k in ("auroc", "auprc", "sens", "ece", "mean_conf", "gap"):
        j = KEYS.index(k); nd = 4 if k in ("ece", "gap") else 3
        print(f"\nTable 11: {k}, mean over 5 seeds (difference from clean)")
        print(pd.DataFrame({l: [f"{point[l][i, j]:.{nd}f} ({point[l][i, j] - point[l][0, j]:+.{nd}f})" for i in range(nC)]
                            for l in MODELS}, index=labels).to_string())
    for k in ("auroc", "ece"):
        j = KEYS.index(k); nd = 4 if k == "ece" else 3
        print(f"\nDifference from clean with 95% patient-level CI: {k}")
        r = {}
        for l in MODELS:
            col = []
            for i in range(1, nC):
                lo, hi = pct(rep[l][:, i, j] - rep[l][:, 0, j])
                col.append(f"{point[l][i, j] - point[l][0, j]:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]")
            r[l] = col
        print(pd.DataFrame(r, index=labels[1:]).to_string())
    for k in ("auroc", "sens", "ece"):
        print(f"\nDose-response slope per severity step (clean = 0 to 5): {k}")
        s = sl[sl.metric == k]
        print(pd.DataFrame({l: [f"{r.slope_per_step:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] rho={r.spearman_rho:+.2f}"
                                for t in TYPES for r in s[(s.model == l) & (s.type == t)].itertuples()] for l in MODELS},
                           index=TYPES).to_string())
    print("\nNative low-minus-high gap vs the range of synthetic gaps (point estimates)")
    print(cmp_.round(4).to_string(index=False))
    figure8(point, rep, out, int(y.sum()))
    print("\nsaved e24_table11_numeric.csv, e24_slopes.csv, e24_native_vs_synthetic.csv, e24_figure8_dose_response.png/pdf in", out)


def figure8(point, rep, out, npos):
    rows = (("auroc", "AUROC"), ("sens", "Sensitivity (fixed threshold)"), ("ece", "ECE (equal mass)"))
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 6.8), sharex=True, sharey="row")   # same y range across degradation types
    for ri, (k, yl) in enumerate(rows):
        j = KEYS.index(k)
        for ti, t in enumerate(TYPES):
            ax = axes[ri, ti]
            idx = [0] + [CONDS.index((t, s)) for s in range(1, 6)]
            for l in MODELS:
                lo = np.array([pct(rep[l][:, i, j])[0] for i in idx]); hi = np.array([pct(rep[l][:, i, j])[1] for i in idx])
                ax.plot(range(6), point[l][idx, j], "o-", color=COL[l], ms=3, lw=1.1, label=l)
                ax.fill_between(range(6), lo, hi, color=COL[l], alpha=0.15, lw=0)
            if ri == 0:
                v = GRID[t]["values"]
                rng_txt = (f"gamma {v[0][0]} to {v[-1][0]}\nvignette {v[0][1]} to {v[-1][1]}" if t == "illumination"
                           else f"sigma {v[0]} to {v[-1]}" + (" px" if t == "blur" else " grey levels"))
                ax.set_title(f"{GRID[t]['title']}\n{rng_txt}", fontsize=7.5)
            if ti == 0:
                ax.set_ylabel(yl)
            ax.set_xticks(range(6))
            if ri == 2:
                ax.set_xlabel("Severity (0 = clean)")
            ax.text(-0.22 if ti == 0 else -0.12, 1.05, "abcdefghi"[ri * 3 + ti], transform=ax.transAxes, fontsize=10, fontweight="bold")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.text(0.5, -0.01, f"High-quality test images only ({npos} positives). Lines: mean of 5 seeds; bands: 95% patient-level "
             "bootstrap CI. Severities 1 to 5 use the fixed grid in e24_grid_fixed.json.", ha="center", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"e24_figure8_dose_response.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="stage2")
    ap.add_argument("--root", default=os.environ.get("BRSET_ROOT", "data/brset"))
    ap.add_argument("--labels", default=os.environ.get("BRSET_LABELS", "labels.csv"))
    ap.add_argument("--cache", default=os.path.join(os.environ.get("BRSET_CACHE", "brset_cache"), "rgb_384.npy"))
    ap.add_argument("--stage2", default="", help="folder with stage2_table6_gaps.csv (native gaps)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--example_index", type=int, default=0)
    ap.add_argument("--examples_only", action="store_true")
    ap.add_argument("--analysis_only", action="store_true")
    ap.add_argument("--fig_only", action="store_true", help="redraw Figure 8 from the saved e24_bootstrap.npz (seconds)")
    a = ap.parse_args()
    if a.examples_only:
        examples(a); return
    if a.fig_only:
        z = np.load(Path(a.out) / "e24_bootstrap.npz")
        figure8({l: z[f"point_{i}"] for i, l in enumerate(MODELS)}, {l: z[f"rep_{i}"] for i, l in enumerate(MODELS)},
                Path(a.out), int(z["npos"]))
        print("redrew e24_figure8_dose_response in", a.out); return
    if not a.analysis_only:
        inference(a)
    analysis(a)


if __name__ == "__main__":
    main()
