"""stage3_check.py - health check of the Stage 3 referable-DR runs before any analysis (no model is run, no test-set tuning).

For the two Stage 3 architectures (stage3_selection.json) and the four inputs (rgb = Stage 1 seeds 0 to 2; clahe, green,
vessel = Stage 3) it checks, for every run:
  * files exist (config.json, thr.json, preds_val.csv, preds_test.csv, best.pt);
  * config.json matches the plan (task dr, preprocessing, seed, frozen learning rate, 20 epochs, size 384);
  * the saved test logits are float32-quality (many distinct values, no NaN) and the image order equals the RGB reference;
  * validation AUPRC (the training-time selection score) and test AUROC, AUPRC, sensitivity and specificity at the
    validation-fixed 90%-sensitivity threshold.
A run is flagged if its validation AUPRC is below 0.5 (the prevalence is about 0.06), if the logits are constant or have fewer
than 1000 distinct values, or if the configuration differs. Test numbers are shown only to spot broken runs; nothing is tuned.

    !"{sys.executable}" stage3_check.py --runs C:/brset_runs --out C:/brset_runs/stage2
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PREPS = ["rgb", "clahe", "green", "vessel"]
NAMES = {"efficientnet_b3": "EfficientNet-B3", "resnet50": "ResNet-50", "densenet121": "DenseNet-121",
         "vit_base_patch16_224": "ViT-B/16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=".")
    ap.add_argument("--sel", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    sel = json.load(open(a.sel or out / "stage3_selection.json"))
    tags = [sel["selected_cnn"], sel["vit"]]
    ref_ids = None
    rows, problems = [], []
    for tag in tags:
        lr_ref = json.load(open(runs / f"dr_{tag}_rgb_s0" / "config.json"))["lr"]
        for prep in PREPS:
            for s in a.seeds:
                name = f"dr_{tag}_{prep}_s{s}"
                d = runs / name
                flags = []
                need = ["config.json", "thr.json", "preds_val.csv", "preds_test.csv", "best.pt"]
                miss = [f for f in need if not (d / f).exists()]
                if miss:
                    problems.append(f"{name}: missing {miss}")
                    continue
                c = json.load(open(d / "config.json"))
                for k, v in [("task", "dr"), ("prep", prep), ("seed", s), ("epochs", 20), ("size", 384)]:
                    if c.get(k) != v:
                        flags.append(f"config {k}={c.get(k)} (expected {v})")
                if abs(float(c["lr"]) - float(lr_ref)) > 1e-12:
                    flags.append(f"lr {c['lr']} differs from the frozen {lr_ref}")
                va = pd.read_csv(d / "preds_val.csv", usecols=["y_0", "logit_0"])
                te = pd.read_csv(d / "preds_test.csv")
                if ref_ids is None:
                    ref_ids = te["image_id"].values
                if not (te["image_id"].values == ref_ids).all():
                    flags.append("test image order differs")
                lg = te["logit_0"].values
                if np.isnan(lg).any():
                    flags.append("NaN logits")
                n_unique = len(np.unique(lg))
                if n_unique < 1000:
                    flags.append(f"only {n_unique} distinct test logits")
                thr = json.load(open(d / "thr.json"))["sens90"]
                p = 1 / (1 + np.exp(-lg)); y = te["y_0"].values.astype(int)
                pred = p >= thr
                v_ap = average_precision_score(va["y_0"].values.astype(int), va["logit_0"].values)
                if v_ap < 0.5:
                    flags.append(f"validation AUPRC {v_ap:.3f} below 0.5")
                rows.append(dict(architecture=NAMES[tag], transform=prep, seed=s, val_auprc=v_ap,
                                 test_auroc=roc_auc_score(y, lg), test_auprc=average_precision_score(y, lg),
                                 sens=(pred & (y == 1)).sum() / (y == 1).sum(), spec=(~pred & (y == 0)).sum() / (y == 0).sum(),
                                 distinct_logits=n_unique, threshold=thr, problem="; ".join(flags)))
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
    df = pd.DataFrame(rows)
    df.to_csv(out / "stage3_check_runs.csv", index=False)
    g = df.groupby(["architecture", "transform"], sort=False)
    sm = g.agg(n_runs=("seed", "size"), val_auprc=("val_auprc", "mean"), val_auprc_sd=("val_auprc", "std"),
               test_auroc=("test_auroc", "mean"), test_auroc_sd=("test_auroc", "std"), test_auprc=("test_auprc", "mean"),
               sens=("sens", "mean"), spec=("spec", "mean"), min_distinct=("distinct_logits", "min"))
    print("Per cell (mean over seeds; SD over seeds)\n")
    print(sm.round(4).to_string())
    print("\nPer run\n")
    print(df[["architecture", "transform", "seed", "val_auprc", "test_auroc", "test_auprc", "sens", "spec", "distinct_logits"]]
          .round(4).to_string(index=False))
    bad = df[df["problem"] != ""]
    print("\nFlagged runs:", "none" if bad.empty else "")
    for _, r in bad.iterrows():
        print(f"  {r['architecture']} {r['transform']} seed {r['seed']}: {r['problem']}")
    print(f"\n{len(df)} runs checked ({len(tags) * len(PREPS) * len(a.seeds)} expected); saved stage3_check_runs.csv")


if __name__ == "__main__":
    main()
