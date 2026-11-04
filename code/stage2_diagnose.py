"""stage2_diagnose.py - per-seed diagnostic of the E2.4 results (no GPU, reads the saved logits).

Questions answered
  A. Is the EfficientNet-B3 collapse under mild noise present in every seed, or in a few?
     (per-seed AUROC, AUPRC, sensitivity at the fixed threshold, ECE for the noise severities, all models)
  B. What does noise do to the scores? Median logit of negatives and of positives per seed, clean vs noise 1,
     and the validation-fixed threshold: a collapse of sensitivity with a stable AUROC would be a score SHIFT,
     a collapse of AUROC would be loss of ranking.
  C. Clean-image reproducibility: new clean logits vs the saved Stage 1 logits (median, 99th percentile, maximum
     absolute difference, Spearman correlation) per run.

    !"{sys.executable}" stage2_diagnose.py --runs C:/brset_runs --out C:/brset_runs/stage2
Writes e24_per_seed.csv and e24_clean_reproducibility.csv.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import metrics as M
from stage2_degrade import CONDS, cname, fast_ap, fast_auc
from stage2_quality import MODELS, SEEDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="stage2")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    ref = pd.read_csv(runs / "dr_resnet50_rgb_s0" / "preds_test.csv")
    hq = ref[ref["low_quality"] == 0].reset_index(drop=True)
    y = hq["y_0"].values.astype(int)
    mods = [(l, s) for l in MODELS for s in SEEDS]
    thr = np.array([json.load(open(runs / f"dr_{MODELS[l]}_rgb_s{s}" / "thr.json"))["sens90"] for l, s in mods])
    L = {cname(c): np.load(out / "e24_logits" / f"{cname(c)}.npy") for c in CONDS}       # 20 x n
    rows = []
    for c in CONDS:
        lg = L[cname(c)]
        for i, (l, s) in enumerate(mods):
            p = M.sigmoid(lg[i]); pred = p >= thr[i]
            rows.append(dict(model=l, seed=s, condition=cname(c), auroc=fast_auc(y, p), auprc=fast_ap(y, p),
                             sens=(pred & (y == 1)).sum() / (y == 1).sum(), spec=(~pred & (y == 0)).sum() / (y == 0).sum(),
                             ece=M.ece_binary(y, p), median_logit_neg=np.median(lg[i][y == 0]),
                             median_logit_pos=np.median(lg[i][y == 1]), threshold_logit=float(np.log(thr[i] / (1 - thr[i])))))
    d = pd.DataFrame(rows)
    d.to_csv(out / "e24_per_seed.csv", index=False)

    noise = ["clean"] + [f"noise_{k}" for k in range(1, 6)]
    print("A. Per-seed results under noise (rows = seed)")
    for metric in ("auroc", "sens", "ece"):
        for l in MODELS:
            t = d[(d.model == l) & d.condition.isin(noise)].pivot(index="seed", columns="condition", values=metric)[noise]
            print(f"\n{l}: {metric}")
            print(t.round(3).to_string())
    print("\nB. Score shift under noise 1: median logit of negatives / positives (clean -> noise 1), threshold logit")
    for l in MODELS:
        print(f"\n{l}")
        t = []
        for s in SEEDS:
            r0 = d[(d.model == l) & (d.seed == s) & (d.condition == "clean")].iloc[0]
            r1 = d[(d.model == l) & (d.seed == s) & (d.condition == "noise_1")].iloc[0]
            t.append(dict(seed=s, neg_clean=r0.median_logit_neg, neg_noise1=r1.median_logit_neg, pos_clean=r0.median_logit_pos,
                          pos_noise1=r1.median_logit_pos, threshold=r0.threshold_logit,
                          auroc_clean=r0.auroc, auroc_noise1=r1.auroc))
        print(pd.DataFrame(t).round(2).to_string(index=False))

    print("\nC. Clean reproducibility: new clean logits vs saved Stage 1 logits")
    rr = []
    for i, (l, s) in enumerate(mods):
        te = pd.read_csv(runs / f"dr_{MODELS[l]}_rgb_s{s}" / "preds_test.csv").set_index("image_id")
        saved = te.loc[hq["image_id"].values, "logit_0"].values
        dif = np.abs(saved - L["clean"][i])
        rr.append(dict(model=l, seed=s, median_abs_diff=np.median(dif), p99_abs_diff=np.percentile(dif, 99), max_abs_diff=dif.max(),
                       spearman=spearmanr(saved, L["clean"][i]).correlation,
                       max_abs_logit=np.abs(saved).max()))
    rr = pd.DataFrame(rr)
    rr.to_csv(out / "e24_clean_reproducibility.csv", index=False)
    print(rr.round(5).to_string(index=False))
    print("\nsaved e24_per_seed.csv and e24_clean_reproducibility.csv in", out)


if __name__ == "__main__":
    main()
