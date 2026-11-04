"""stage2_camera_counts.py - E2.5 pre-check (no training, no GPU): images, patients and referable-DR positives
per camera and split, so we can see whether a single-camera model has enough data before we spend GPU time.

    !"{sys.executable}" stage2_camera_counts.py --out C:/brset_runs/stage2
Uses the same environment variables as the rest of the pipeline (BRSET_ROOT, BRSET_LABELS, ...) and the fixed split.
Writes e25_camera_counts.csv.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd

from data import Cfg, attach_split, load_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=Cfg.root)
    ap.add_argument("--out", default="stage2")
    a = ap.parse_args()
    cfg = Cfg(root=a.root)
    df = attach_split(load_labels(cfg), cfg)
    df["camera_name"] = df.camera_name.astype(str).str.strip().str.replace("NIKON", "Nikon", regex=False)
    rows = []
    for (cam, sp), g in df.groupby(["camera_name", "split"]):
        hq = g[g.low_quality == 0]
        rows.append(dict(camera=cam, split=sp, images=len(g), patients=g.patient_id.nunique(), positives=int(g.y_dr.sum()),
                         prevalence=g.y_dr.mean(), hq_images=len(hq), hq_positives=int(hq.y_dr.sum()),
                         lq_images=len(g) - len(hq), lq_positives=int(g.y_dr.sum() - hq.y_dr.sum())))
    t = pd.DataFrame(rows)
    t["split"] = pd.Categorical(t.split, ["train", "val", "test"])
    t = t.sort_values(["camera", "split"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(a.out) / "e25_camera_counts.csv", index=False)
    print(t.round(4).to_string(index=False))
    print("\nPatients with images from more than one camera:",
          int((df.groupby("patient_id").camera_name.nunique() > 1).sum()), "(they stay in one split, so no patient is in both train and test)")
    print("Rule from the plan: a stratum with fewer than 30 positives is descriptive only for AUROC, AUPRC and sensitivity.")


if __name__ == "__main__":
    main()
