"""table3.py - Stage 1 main results (Table 3), paired model comparisons (Figure 4 data), parameters, GPU-hours.

Reads the FINAL float32 test predictions of the referable-DR runs on the main split:
    <runs>/dr_<arch>_rgb_s<seed>/preds_test.csv  and  thr.json  (validation-fixed 90%-sensitivity threshold)

Bootstrap design (patient level):
  * each replicate resamples PATIENTS with replacement; the SAME resample is used for every model and every seed
    (so model differences are paired);
  * in each replicate every metric is computed for each of the 5 seeds and averaged over seeds;
  * 95% CI = 2.5th and 97.5th percentile over replicates; point estimate = mean over seeds on the full test set;
  * seed SD = SD across the 5 seeds on the full test set.
Pairwise differences: two-sided bootstrap p-value, Holm-corrected within each metric across the 6 model pairs.

    !"{sys.executable}" table3.py --runs C:/brset_runs            (about 10 minutes; --n_boot 50 for a quick test)
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path

import numpy as np
import pandas as pd

import metrics as M

MODELS = {"ResNet-50": "resnet50", "DenseNet-121": "densenet121",
          "EfficientNet-B3": "efficientnet_b3", "ViT-B/16": "vit_base_patch16_224"}
FULL_TAG = {"resnet50": "resnet50", "densenet121": "densenet121", "efficientnet_b3": "efficientnet_b3",
            "vit_base_patch16_224": "vit_base_patch16_224.augreg_in21k_ft_in1k"}
SEEDS = range(5)
KEYS = ["auroc", "auprc", "sens", "spec", "ppv", "macro_f1", "brier", "ece", "ece_width"]

# Seconds to finish 20 epochs (including per-epoch validation) read from the training logs, RTX 4090 Laptop GPU.
# EfficientNet-B3 uses the frozen learning rate 2e-4 (seed 0 from the tuning run), the others 1e-4 (ViT 5e-5).
TRAIN_SECONDS = {
    "resnet50": [1915, 2026, 2128, 2134, 2136],
    "densenet121": [2079, 2075, 2211, 2183, 2268],
    "efficientnet_b3": [2840, 2682, 2673, 2661, 2619],
    "vit_base_patch16_224": [4072, 3903, 4029, 4023, 3979],
}


def ece_width(y, p, n_bins=10):
    """Positive-class ECE with 10 equal-width bins (for comparison with FOCUS)."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(n_bins) if (idx == b).any()))


def metric_row(y, p, thr):
    r = M.binary_summary(y, p, thr)
    out = {k: float(r[k]) for k in KEYS if k != "ece_width"}
    out["ece_width"] = ece_width(y, p)
    return out


def n_params(arch):
    try:
        from train import build_model
        m = build_model(FULL_TAG[arch], 1, 384, pretrained=False)
        return sum(p.numel() for p in m.parameters()) / 1e6
    except Exception as e:                      # timm / torch not importable
        print("parameter count skipped for", arch, "-", type(e).__name__)
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = Path(a.runs)

    # ---- load predictions
    data, ref = {}, None
    for label, arch in MODELS.items():
        data[label] = []
        for s in SEEDS:
            d = runs / f"dr_{arch}_rgb_s{s}"
            te = pd.read_csv(d / "preds_test.csv")
            thr = json.load(open(d / "thr.json"))["sens90"]
            if ref is None:
                ref = te[["image_id", "patient_id"]].copy()
            assert (te["image_id"].values == ref["image_id"].values).all(), f"image order differs in {d}"
            data[label].append((te["y_0"].values.astype(int), M.sigmoid(te["logit_0"].values), thr))
    by_pat = list(ref.groupby("patient_id").indices.values())
    print(f"{len(ref)} test images, {len(by_pat)} patients, models: {list(MODELS)}")

    # ---- point estimates and seed SD (full test set)
    point = {m: pd.DataFrame([metric_row(*r) for r in rs]) for m, rs in data.items()}
    est = {m: point[m].mean() for m in MODELS}
    sd = {m: point[m].std(ddof=1) for m in MODELS}

    # ---- patient-level bootstrap, paired across models
    rng = np.random.default_rng(a.seed)
    rep = {m: np.zeros((a.n_boot, len(KEYS))) for m in MODELS}
    for b in range(a.n_boot):
        pick = rng.integers(0, len(by_pat), len(by_pat))
        idx = np.concatenate([by_pat[i] for i in pick])
        for m, rs in data.items():
            vals = pd.DataFrame([metric_row(y[idx], p[idx], thr) for y, p, thr in rs])
            rep[m][b] = vals[KEYS].mean().values
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)

    # ---- Table 3
    long, cells = [], {}
    for m in MODELS:
        for j, k in enumerate(KEYS):
            lo, hi = np.percentile(rep[m][:, j], [2.5, 97.5])
            long.append(dict(model=m, metric=k, mean_over_seeds=est[m][k], ci_lo=lo, ci_hi=hi, seed_sd=sd[m][k]))
            nd = 4 if k in ("brier", "ece", "ece_width") else 3
            cells[(m, k)] = f"{est[m][k]:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}] (SD {sd[m][k]:.{nd}f})"
    pd.DataFrame(long).to_csv(runs / "stage1_table3_numeric.csv", index=False)
    t3 = pd.DataFrame({k: {m: cells[(m, k)] for m in MODELS} for k in KEYS})
    extra = pd.DataFrame({
        "parameters_M": {m: n_params(arch) for m, arch in MODELS.items()},
        "gpu_hours_5_seeds": {m: sum(TRAIN_SECONDS[arch]) / 3600 for m, arch in MODELS.items()},
        "minutes_per_run": {m: np.mean(TRAIN_SECONDS[arch]) / 60 for m, arch in MODELS.items()}})
    t3 = pd.concat([t3, extra.round(2)], axis=1)
    t3.to_csv(runs / "stage1_table3.csv")
    print("\nTable 3: mean over 5 seeds [95% patient-level CI] (seed SD)")
    for k in KEYS:
        print(f"\n{k}")
        print(t3[k].to_string())
    print("\nparameters (millions), GPU-hours for 5 seeds, minutes per run")
    print(extra.round(2).to_string())

    # ---- paired differences (Figure 4 data)
    rows = []
    for metric in ("auroc", "auprc"):
        j = KEYS.index(metric)
        pairs, pv, tmp = list(itertools.combinations(MODELS, 2)), [], []
        for m1, m2 in pairs:
            d = rep[m1][:, j] - rep[m2][:, j]
            pt = est[m1][metric] - est[m2][metric]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (a.n_boot + 1))
            pv.append(p)
            tmp.append(dict(metric=metric, model_a=m1, model_b=m2, diff_a_minus_b=pt, ci_lo=lo, ci_hi=hi, p_raw=p))
        adj = M.holm(pv)
        for r, q in zip(tmp, adj):
            r["p_holm"] = float(q)
            rows.append(r)
    pw = pd.DataFrame(rows)
    pw.to_csv(runs / "stage1_pairwise.csv", index=False)
    np.savez(runs / "stage1_bootstrap_replicates.npz", keys=np.array(KEYS),
             **{m.replace("/", "_"): rep[m] for m in MODELS})
    print("\nPaired differences (a minus b), Holm-corrected p within each metric:")
    print(pw.round(4).to_string(index=False))
    print("\nsaved: stage1_table3.csv, stage1_table3_numeric.csv, stage1_pairwise.csv, stage1_bootstrap_replicates.npz")


if __name__ == "__main__":
    main()
