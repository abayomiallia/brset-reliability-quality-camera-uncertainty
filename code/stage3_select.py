"""stage3_select.py - Stage 3, step 1: choose the CNN for Stage 3 and check the preprocessing caches.

Registration (Section 6): the Stage 3 architectures are "the best CNN by mean validation AUPRC over the 5 Stage 1 seeds,
and ViT-B/16". This script computes that mean for ResNet-50, DenseNet-121 and EfficientNet-B3 from the saved float32
validation predictions (preds_val.csv of the RGB referable-DR runs, seeds 0 to 4), picks the highest, and writes the
decision to <out>/stage3_selection.json BEFORE any Stage 3 run exists. No test-set data is read.

It also checks that the four preprocessing caches (rgb, clahe, green, vessel) exist and look right.

    import sys
    !"{sys.executable}" stage3_select.py --runs C:/brset_runs --out C:/brset_runs/stage2 --cache C:/brset_cache
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

CNNS = ["resnet50", "densenet121", "efficientnet_b3"]
VIT = "vit_base_patch16_224"
PREPS = ["rgb", "clahe", "green", "vessel"]


def val_auprc(run_dir: Path) -> tuple[float, int, int]:
    d = pd.read_csv(run_dir / "preds_val.csv", usecols=["y_0", "logit_0"])
    y = d.y_0.values.astype(int)
    # AUPRC from the logits: monotone in the probability, and it cannot create ties by sigmoid saturation
    return float(average_precision_score(y, d.logit_0.values)), len(d), int(y.sum())


def check_caches(cache: Path, size: int, n_probe: int = 64) -> bool:
    ok, shapes = True, {}
    rng = np.random.default_rng(0)
    print("\nPreprocessing caches")
    for p in PREPS:
        f = cache / f"{p}_{size}.npy"
        if not f.exists():
            print(f"  {p:7s} MISSING: {f}")
            ok = False
            continue
        x = np.load(f, mmap_mode="r")
        shapes[p] = x.shape
        idx = np.sort(rng.choice(x.shape[0], size=min(n_probe, x.shape[0]), replace=False))
        s = np.asarray(x[idx])
        same = bool((s[..., 0] == s[..., 1]).all() and (s[..., 1] == s[..., 2]).all())
        zero_frac = float((s.reshape(len(idx), -1).max(1) == 0).mean())
        print(f"  {p:7s} shape {x.shape} dtype {x.dtype} size {f.stat().st_size / 1e9:.1f} GB  "
              f"mean pixel {s.mean():6.1f}  all-black images in sample {zero_frac:.0%}  channels identical {same}")
        if zero_frac > 0:
            print(f"          WARNING: {p} cache has all-black images (not fully built?)")
            ok = False
        if p in ("green", "vessel") and not same:
            print(f"          WARNING: {p} should have three identical channels")
            ok = False
        if p in ("rgb", "clahe") and same:
            print(f"          WARNING: {p} should be a colour image")
            ok = False
    if len(set(shapes.values())) > 1:
        print("  WARNING: caches differ in shape:", shapes)
        ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=".")
    ap.add_argument("--cache", default=os.environ.get("BRSET_CACHE", "brset_cache"))
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, miss = [], []
    for tag in CNNS + [VIT]:
        for s in a.seeds:
            rd = runs / f"dr_{tag}_rgb_s{s}"
            if not (rd / "preds_val.csv").exists():
                miss.append(str(rd)); continue
            v, n, npos = val_auprc(rd)
            rows.append(dict(tag=tag, seed=s, val_auprc=v, n_val=n, n_val_pos=npos))
    if miss:
        raise SystemExit("missing Stage 1 validation predictions:\n  " + "\n  ".join(miss))
    d = pd.DataFrame(rows)
    assert d.groupby("tag").n_val.nunique().max() == 1 and d.n_val.nunique() == 1, "validation sets differ between runs"
    sm = d.groupby("tag").val_auprc.agg(["mean", "std", "min", "max", "count"]).reindex(CNNS + [VIT])
    print(f"Validation AUPRC (referable DR, RGB, seeds {a.seeds}; {int(d.n_val.iloc[0])} validation images, "
          f"{int(d.n_val_pos.iloc[0])} positives)\n")
    print(sm.round(4).to_string())
    print("\nper seed:")
    print(d.pivot(index="seed", columns="tag", values="val_auprc")[CNNS + [VIT]].round(4).to_string())

    best = sm.loc[CNNS, "mean"].idxmax()
    gap = float(sm.loc[CNNS, "mean"].sort_values(ascending=False).diff().abs().iloc[1])
    cfg = {t: json.load(open(runs / f"dr_{t}_rgb_s0" / "config.json")) for t in (best, VIT)}
    print(f"\nSelected CNN: {best}   (mean validation AUPRC {sm.loc[best, 'mean']:.4f}; "
          f"lead over the second CNN {gap:.4f}, seed SD {sm.loc[best, 'std']:.4f})")
    print(f"Fixed ViT   : {VIT}")
    if gap < sm.loc[best, "std"]:
        print("  NOTE: the lead is smaller than the seed SD. The registered rule has no margin, so the choice stands;"
              " report this in the paper.")

    rec = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), rule="best CNN by mean validation AUPRC over Stage 1 seeds "
               + str(a.seeds) + " (RGB, referable DR); ViT-B/16 fixed", selected_cnn=best, vit=VIT,
               arch_cnn=cfg[best]["arch"], arch_vit=cfg[VIT]["arch"], lr_cnn=cfg[best]["lr"], lr_vit=cfg[VIT]["lr"],
               table=sm.round(6).reset_index().to_dict("records"))
    json.dump(rec, open(out / "stage3_selection.json", "w"), indent=2)
    d.to_csv(out / "stage3_selection_perseed.csv", index=False)
    print(f"\nsaved {out / 'stage3_selection.json'} and stage3_selection_perseed.csv")

    ok = check_caches(Path(a.cache), a.size)
    print("\nCache check:", "OK" if ok else "PROBLEMS FOUND (see warnings above)")


if __name__ == "__main__":
    main()
