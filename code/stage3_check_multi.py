"""stage3_check_multi.py - health check of the Stage 3 multi-label runs before E3.5 (no model is run, no tuning).

For the two Stage 3 architectures (stage3_selection.json) and the four inputs (rgb = Stage 1 multi seeds 0 to 2; clahe, green,
vessel = Stage 3) it checks, for every run:
  * files exist (config.json, preds_val.csv, preds_test.csv, best.pt);
  * config.json matches the plan (task multi, preprocessing, seed, 20 epochs, size 384, the learning rate of the RGB multi run of the
    same architecture) and the finding list and order equal the reference run's;
  * test labels and image order equal the reference run's; logits have no NaN and at least 1000 distinct values in every finding column;
  * macro validation AUPRC (training-time selection score, over findings with positives) and, only to spot broken runs, test macro AUROC
    and macro AUPRC and the dataset-DR-label AUROC (finding 0).
A run is flagged if any check fails or if the macro validation AUPRC is below 0.4. Test numbers are shown only to spot broken runs.
Writes <out>/stage3_check_multi_runs.csv.

    !"{sys.executable}" stage3_check_multi.py --runs C:/brset_runs --out C:/brset_runs/stage2
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PREPS = ["rgb", "clahe", "green", "vessel"]
NAMES = {"efficientnet_b3": "EfficientNet-B3", "resnet50": "ResNet-50", "densenet121": "DenseNet-121", "vit_base_patch16_224": "ViT-B/16"}


def mats(df, K):
    return (np.stack([df[f"y_{k}"].values for k in range(K)], 1).astype(int),
            np.stack([df[f"logit_{k}"].values for k in range(K)], 1))


def macro(y, lg, fn):
    v = [fn(y[:, k], lg[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return float(np.mean(v)) if v else np.nan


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
    ref_lab = ref_ids = ref_y = None
    rows, problems = [], []
    for tag in tags:
        lr_ref = float(json.load(open(runs / f"multi_{tag}_rgb_s0" / "config.json"))["lr"])
        for prep in PREPS:
            for s in a.seeds:
                name = f"multi_{tag}_{prep}_s{s}"
                d = runs / name
                flags = []
                miss = [f for f in ["config.json", "preds_val.csv", "preds_test.csv", "best.pt"] if not (d / f).exists()]
                if miss:
                    problems.append(f"{name}: missing {miss}")
                    continue
                c = json.load(open(d / "config.json"))
                for k, v in [("task", "multi"), ("prep", prep), ("seed", s), ("epochs", 20), ("size", 384)]:
                    if c.get(k) != v:
                        flags.append(f"config {k}={c.get(k)} (expected {v})")
                if abs(float(c["lr"]) - lr_ref) > 1e-12:
                    flags.append(f"lr {c['lr']} differs from the RGB multi run {lr_ref}")
                lab = c["label_cols"]; K = len(lab)
                if ref_lab is None:
                    ref_lab = lab
                if lab != ref_lab:
                    flags.append("finding list or order differs from the reference run")
                    continue
                te = pd.read_csv(d / "preds_test.csv"); va = pd.read_csv(d / "preds_val.csv")
                y, lg = mats(te, K); yv, lv = mats(va, K)
                if ref_ids is None:
                    ref_ids, ref_y = te["image_id"].values, y
                if not (te["image_id"].values == ref_ids).all():
                    flags.append("test image order differs")
                if not (y == ref_y).all():
                    flags.append("test labels differ")
                if np.isnan(lg).any():
                    flags.append("NaN logits")
                nu = min(len(np.unique(lg[:, k])) for k in range(K))
                if nu < 1000:
                    flags.append(f"a finding has only {nu} distinct test logits")
                mv = macro(yv, lv, average_precision_score)
                if not mv >= 0.4:
                    flags.append(f"macro validation AUPRC {mv:.3f} below 0.4")
                rows.append(dict(architecture=NAMES[tag], transform=prep, seed=s, n_findings=K, val_macro_auprc=mv,
                                 test_macro_auroc=macro(y, lg, roc_auc_score), test_macro_auprc=macro(y, lg, average_precision_score),
                                 test_auroc_dr_label=roc_auc_score(y[:, 0], lg[:, 0]), min_distinct_logits=nu, problem="; ".join(flags)))
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "stage3_check_multi_runs.csv", index=False)
    print(f"Findings ({len(ref_lab)}): {ref_lab}\n")
    sm = df.groupby(["architecture", "transform"], sort=False).agg(
        n_runs=("seed", "size"), val_macro_auprc=("val_macro_auprc", "mean"), test_macro_auroc=("test_macro_auroc", "mean"),
        test_macro_auprc=("test_macro_auprc", "mean"), test_auroc_dr_label=("test_auroc_dr_label", "mean"),
        min_distinct=("min_distinct_logits", "min"))
    print("Per cell (mean over seeds)\n"); print(sm.round(4).to_string())
    print("\nPer run\n")
    print(df.drop(columns=["problem", "n_findings"]).round(4).to_string(index=False))
    bad = df[df["problem"] != ""]
    print("\nFlagged runs:", "none" if bad.empty else "")
    for _, r in bad.iterrows():
        print(f"  {r['architecture']} {r['transform']} seed {r['seed']}: {r['problem']}")
    print(f"\n{len(df)} runs checked ({len(tags) * len(PREPS) * len(a.seeds)} expected); saved stage3_check_multi_runs.csv")


if __name__ == "__main__":
    main()
