"""stage4_group_sizes.py - Supplementary Table S7: images, patients and positives for every group used in Stage 4 tables.

Counts come from the saved Stage 4 arrays (unc_val.npz, unc_test.npz), the same images the tables use. Groups: all images, high and low quality,
Canon and Nikon, camera x quality, and the true-class cells (positives, negatives, and quality x class) used in Tables 20 and S6.
Patients are distinct patient_id values in the group; a patient can appear in several groups, so patient counts do not add up across groups.

    !"{sys.executable}" stage4_group_sizes.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4
Writes stage4_tableS7_group_sizes.csv and paper/tableS7_paper.*
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paper_tables import T, write
from stage4_lib import load_split


def groups(d):
    y, lq = d["y"].astype(int), d["low_quality"].astype(int)
    cam = pd.Series(d["camera_name"]).astype(str).str.strip().str.split().str[0].str.capitalize().values
    one = np.ones(len(y), bool)
    g = {"All images": one, "High quality": lq == 0, "Low quality": lq == 1, "Canon": cam == "Canon", "Nikon": cam == "Nikon",
         "Canon, high quality": (cam == "Canon") & (lq == 0), "Canon, low quality": (cam == "Canon") & (lq == 1),
         "Nikon, high quality": (cam == "Nikon") & (lq == 0), "Nikon, low quality": (cam == "Nikon") & (lq == 1),
         "Positives": y == 1, "Negatives": y == 0,
         "High quality, positives": (lq == 0) & (y == 1), "High quality, negatives": (lq == 0) & (y == 0),
         "Low quality, positives": (lq == 1) & (y == 1), "Low quality, negatives": (lq == 1) & (y == 0),
         "Canon, positives": (cam == "Canon") & (y == 1), "Nikon, positives": (cam == "Nikon") & (y == 1)}
    pid = np.asarray(d["patient_id"])
    return {k: (int(m.sum()), int(len(set(pid[m]))), int(y[m].sum())) for k, m in g.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or a.stage4); (out / "paper").mkdir(parents=True, exist_ok=True)
    res = {s: groups(load_split(a.stage4, s)) for s in ("val", "test")}
    rows = [dict(group=k, **{f"{s}_{n}": v for s in res for n, v in zip(("images", "patients", "positives"), res[s][k])}) for k in res["test"]]
    df = pd.DataFrame(rows); df.to_csv(out / "stage4_tableS7_group_sizes.csv", index=False)
    notes = ["Counts from the saved Stage 4 arrays (referable diabetic retinopathy; positives = referable). Patients are distinct patient identifiers in the group; "
             "a patient can appear in several groups (for example both cameras), so patient counts do not add up across groups. "
             "Groups with fewer than 30 positives are reported as descriptive only in the other tables."]
    t = T("tableS7_paper", "Table S7. Sample sizes of every group used in Stage 4: images, patients and positives.",
          ["Group", "Test images", "Test patients", "Test positives", "Validation images", "Validation patients", "Validation positives"],
          [4.0, 2.2, 2.2, 2.2, 2.4, 2.4, 2.4], notes)
    t.nlabel = 1; t.portrait = True
    for r in rows:
        t.add(r["group"], *(f"{r[f'{s}_{n}']:,}" for s in ("test", "val") for n in ("images", "patients", "positives")))
    write(t, out / "paper")
    print(df.to_string(index=False)); print("saved Table S7 files in", out)


if __name__ == "__main__":
    main()
