"""stage3_winner.py - formal Stage 3 winner for Stage 4 (registration, Section 6, Stage 4 model).

Rule: the (architecture, transform) pair with the HIGHEST mean validation AUPRC over its 3 Stage 3 seeds (0 to 2) on the primary
referable-DR task, with NO margin rule. Eight cells compete: the selected CNN and ViT-B/16, each with RGB (Stage 1 seeds 0 to 2),
CLAHE, green channel and vesselness. Only validation predictions are read (preds_val.csv logits); no test data are opened.
The decision, the date and the full table are written to <out>/stage3_winner.json BEFORE any Stage 4 run exists.
The winner is then trained with 5 seeds (0 to 4): the script lists which of those runs exist and prints the command for the missing ones.

    !"{sys.executable}" stage3_winner.py --runs C:/brset_runs --out C:/brset_runs/stage2
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PREPS = ["rgb", "clahe", "green", "vessel"]
NAMES = {"efficientnet_b3": "EfficientNet-B3", "resnet50": "ResNet-50", "densenet121": "DenseNet-121", "vit_base_patch16_224": "ViT-B/16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default=".")
    ap.add_argument("--sel", default=None); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--final_seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    sel = json.load(open(a.sel or out / "stage3_selection.json")); tags = [sel["selected_cnn"], sel["vit"]]
    rows, nval = [], set()
    for t in tags:
        for p in PREPS:
            for s in a.seeds:
                f = runs / f"dr_{t}_{p}_s{s}" / "preds_val.csv"
                if not f.exists():
                    raise SystemExit(f"missing validation predictions: {f}")
                d = pd.read_csv(f, usecols=["y_0", "logit_0"]); nval.add((len(d), int(d.y_0.sum())))
                rows.append(dict(tag=t, architecture=NAMES[t], transform=p, seed=s,
                                 val_auprc=float(average_precision_score(d.y_0.values.astype(int), d.logit_0.values))))
    assert len(nval) == 1, f"validation sets differ between runs: {nval}"
    d = pd.DataFrame(rows)
    sm = d.groupby(["tag", "architecture", "transform"], sort=False).val_auprc.agg(["mean", "std", "min", "max", "count"]).reset_index()
    sm = sm.sort_values("mean", ascending=False).reset_index(drop=True)
    print(f"Validation AUPRC, referable DR, seeds {a.seeds}; {nval.pop()} (images, positives)\n")
    print(sm.drop(columns="tag").round(4).to_string(index=False))
    print("\nper seed\n" + d.pivot_table(index=["architecture", "transform"], columns="seed", values="val_auprc", sort=False).round(4).to_string())
    w, r2 = sm.iloc[0], sm.iloc[1]
    if np.isclose(w["mean"], r2["mean"], rtol=0, atol=1e-12):
        raise SystemExit("exact tie between the top two cells: the registered rule has no tie-break; stop and decide before Stage 4")
    gap = float(w["mean"] - r2["mean"])
    print(f"\nWINNER: {w['architecture']} with {w['transform']} input (mean validation AUPRC {w['mean']:.4f}, seed SD {w['std']:.4f}); "
          f"lead over the runner-up ({r2['architecture']} {r2['transform']}) {gap:.4f}")
    if gap < w["std"]:
        print("  NOTE: the lead is smaller than the winner's seed SD. The registered rule has no margin, so the choice stands; report this in the paper.")
    have = [s for s in a.final_seeds if (runs / f"dr_{w['tag']}_{w['transform']}_s{s}" / "preds_test.csv").exists()]
    need = [s for s in a.final_seeds if s not in have]
    print(f"Stage 4 needs seeds {a.final_seeds}: finished {have}; to train {need if need else 'none'}")
    cmd = None
    if need and w["transform"] != "rgb":
        cmd = (f'!"{{sys.executable}}" run_stage3.py --runs C:/brset_runs --task dr --preps {w["transform"]} --seeds '
               + " ".join(map(str, need)) + f' --archs {w["tag"]}')
        print("\nTo add the missing seeds (run from the folder with train.py and splits/):\n  " + cmd)
    elif need:
        print("The winner is RGB: the missing seeds must be trained with the Stage 1 launcher (run_all), not run_stage3.py.")
    rec = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"),
               rule="highest mean validation AUPRC over Stage 3 seeds " + str(a.seeds) + ", referable DR, no margin rule; RGB cells are Stage 1 seeds",
               winner_tag=w["tag"], winner_architecture=w["architecture"], winner_transform=w["transform"],
               winner_mean_val_auprc=float(w["mean"]), winner_seed_sd=float(w["std"]), lead_over_runner_up=gap,
               runner_up=f"{r2['architecture']} {r2['transform']}", final_seeds=a.final_seeds, seeds_finished=have, seeds_to_train=need,
               table=sm.round(6).to_dict("records"))
    json.dump(rec, open(out / "stage3_winner.json", "w"), indent=2)
    d.to_csv(out / "stage3_winner_perseed.csv", index=False)
    print(f"\nsaved {out / 'stage3_winner.json'} and stage3_winner_perseed.csv")


if __name__ == "__main__":
    main()
