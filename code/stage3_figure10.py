"""stage3_figure10.py - Figure 10: example test images for every transform x quality x camera cell.

Rows: high quality / low quality x Canon / Nikon (4 cells, --n examples each); columns: RGB, CLAHE, green channel, vesselness.
Each row shows ONE test image in its four versions, read from the preprocessing caches, so the pictures are exactly what the
models receive (field of view cropped, resized to 384 x 384), before augmentation and normalisation.
Selection: a random test image from each cell with a fixed seed (--seed), so the choice is not hand-picked; with --positive only
referable-DR images are drawn. high quality = no unsatisfactory flag; low quality = at least one (data.py); the flags of the
chosen low-quality images are written to the CSV. Camera is a proxy for centre. No model is run.

Writes <out>/stage3_figure10.png/pdf and <out>/stage3_figure10_images.csv (image id, patient, camera, flags, cache row).

    !"{sys.executable}" stage3_figure10.py --out C:/brset_runs/stage2
    (needs the same BRSET_* environment variables as training; --seed 1 or --positive for other examples)
"""
from __future__ import annotations
import argparse, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import Cfg, attach_split, load_labels

PREPS = [("rgb", "RGB"), ("clahe", "CLAHE"), ("green", "Green channel"), ("vessel", "Vesselness")]
FLAGS = {"lq_focus": "focus", "lq_illum": "illumination", "lq_field": "image field", "lq_artifact": "artifacts"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--cache", default=os.environ.get("BRSET_CACHE", "brset_cache"))
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1, help="examples per cell")
    ap.add_argument("--positive", action="store_true", help="draw only referable-DR images")
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cfg = Cfg(root=a.root) if a.root else Cfg()
    df = attach_split(load_labels(cfg), cfg)
    cam = df["camera_name"].astype(str).str.strip().str.split().str[0].str.capitalize()
    caches = {p: np.load(Path(a.cache) / f"{p}_{a.size}.npy", mmap_mode="r") for p, _ in PREPS}
    for p, x in caches.items():
        assert x.shape[0] == len(df), f"{p} cache has {x.shape[0]} rows but labels have {len(df)}"

    rng = np.random.default_rng(a.seed)
    cells = [(q, c) for q in (0, 1) for c in ("Canon", "Nikon")]
    picks = []
    for q, c in cells:
        m = (df["split"] == "test") & (df["low_quality"] == q) & (cam == c)
        if a.positive:
            m &= df["y_dr"] == 1
        cand = np.where(m.values)[0]
        if len(cand) == 0:
            print(f"no test image for {'low' if q else 'high'} quality, {c}"); continue
        for r in rng.choice(cand, size=min(a.n, len(cand)), replace=False):
            picks.append((q, c, int(r)))

    fig, ax = plt.subplots(len(picks), len(PREPS), figsize=(2.9 * len(PREPS), 2.9 * len(picks)), squeeze=False)
    rows = []
    for i, (q, c, r) in enumerate(picks):
        label = f"{'Low' if q else 'High'} quality, {c}"
        flags = [n for k, n in FLAGS.items() if df.loc[r, k] == 1]
        rows.append(dict(row_in_cache=r, image_id=df.loc[r, "image_id"], patient_id=df.loc[r, "patient_id"], split=df.loc[r, "split"],
                         camera=c, quality="low" if q else "high", unsatisfactory_flags="; ".join(flags),
                         referable_dr=int(df.loc[r, "y_dr"])))
        for j, (p, name) in enumerate(PREPS):
            A = ax[i, j]
            A.imshow(np.asarray(caches[p][r])); A.set_xticks([]); A.set_yticks([])
            for s in A.spines.values():
                s.set_visible(False)
            if i == 0:
                A.set_title(name, fontsize=10)
            if j == 0:
                A.text(-0.04, 0.5, label + (f"\n({', '.join(flags)})" if flags else ""), transform=A.transAxes, rotation=90,
                       va="center", ha="right", fontsize=8.5)
    fig.tight_layout(rect=(0.02, 0, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage3_figure10.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    pd.DataFrame(rows).to_csv(out / "stage3_figure10_images.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nsaved stage3_figure10.png/pdf and stage3_figure10_images.csv in", out)


if __name__ == "__main__":
    main()
