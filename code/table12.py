"""table12.py - manuscript-ready Table 12 (transform x quality x camera) and Table S3 (mean confidence and Brier), docx + csv + md.

Compact portrait layout: one row per group (all images, quality groups, cameras, the four quality x camera cells), one column per
input (RGB, CLAHE, green channel, vesselness), one block per architecture inside each metric panel.

Reads the numeric files written by stage3_analyze.py (nothing is recomputed):
    <stage2>/stage3_table12_cells.csv   estimate, 95% CI, counts for every architecture, transform, group and metric
    <stage2>/stage3_table12_delta.csv   change from RGB with paired CI and Holm-adjusted p
Writes <stage2>/paper/table12_paper.docx/.csv/.md (AUROC, ECE) and tableS3_paper.docx/.csv/.md (mean confidence, Brier).

Cell = estimate (95% patient-level cluster-bootstrap CI).
  dagger  : group with fewer than 30 positives; AUROC is descriptive only, so no CI is given
  asterisk: the change from RGB has Holm-adjusted p < 0.05 (3 transforms within architecture, group and metric)

    !"{sys.executable}" table12.py --stage2 C:/brset_runs/stage2
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np

from paper_tables import STAR, DAG, T, cell, need, write

GROUPS = ["all", "high quality", "low quality", "Canon", "Nikon",
          "high quality, Canon", "high quality, Nikon", "low quality, Canon", "low quality, Nikon"]
GLABEL = {"all": "All images", "high quality": "High quality", "low quality": "Low quality", "Canon": "Canon", "Nikon": "Nikon",
          "high quality, Canon": "High quality, Canon", "high quality, Nikon": "High quality, Nikon",
          "low quality, Canon": "Low quality, Canon", "low quality, Nikon": "Low quality, Nikon"}
INPUTS = [("rgb", "RGB"), ("clahe", "CLAHE"), ("green", "Green"), ("vessel", "Vesselness")]
WIDTHS = [3.25, 2.05, 3.17, 3.17, 3.17, 3.17]          # cm, portrait A4 with 1.5 cm side margins (18 cm usable)


def build(cells, delta, name, caption, panels, notes):
    arch = list(dict.fromkeys(cells["architecture"]))
    n = cells.drop_duplicates("group").set_index("group")
    t = T(name, caption, ["Group", "Images / positives"] + [lab for _, lab in INPUTS], WIDTHS, notes)
    t.nlabel = 2
    t.portrait = True
    for letter, (title, key, nd, sc) in zip("ABCD", panels):
        t.panel(f"{letter}. {title}")
        for a in arch:
            t.sub(a)
            for g in GROUPS:
                r = [GLABEL[g], f"{int(n.loc[g, 'n_img']):,} / {int(n.loc[g, 'n_pos'])}"]
                for code, _ in INPUTS:
                    x = cells[(cells["architecture"] == a) & (cells["transform"] == code) & (cells["group"] == g) & (cells["metric"] == key)]
                    if x.empty:
                        r.append("n/a"); continue
                    x = x.iloc[0]
                    mark = ""
                    if code != "rgb":
                        d = delta[(delta["architecture"] == a) & (delta["transform"] == code) & (delta["group"] == g) & (delta["metric"] == key)]
                        if not d.empty and not bool(d.iloc[0]["descriptive_only"]) and "p_holm" in d.columns \
                                and np.isfinite(d.iloc[0]["p_holm"]) and d.iloc[0]["p_holm"] < 0.05:
                            mark = STAR
                    r.append(cell(x["estimate"] * sc, x["ci_lo"] * sc, x["ci_hi"] * sc, nd, desc=bool(x["descriptive_only"]), mark=mark))
                t.add(*r)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2", default="stage2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.stage2) / "paper"
    out.mkdir(parents=True, exist_ok=True)
    cells = need(Path(a.stage2) / "stage3_table12_cells.csv", "Table 12")
    delta = need(Path(a.stage2) / "stage3_table12_delta.csv", "Table 12 differences")
    if cells is None or delta is None:
        return
    base = ("Mean over 3 seeds with 95% patient-level cluster-bootstrap CIs (2,000 replicates; the same resample for every architecture, input and group). "
            "RGB: Stage 1 seeds 0 to 2. Images / positives: test images and referable-DR positives. Low quality: at least one unsatisfactory flag. "
            "Camera is a proxy for centre.")
    star = (f"{STAR} Change from RGB with Holm-adjusted p < 0.05 (3 transforms within architecture, group and metric); not adjusted across groups "
            "or metrics (exploratory). Changes with CIs: Figure 11 and stage3_table12_delta.csv.")
    t12 = build(cells, delta, "table12_paper",
                "Table 12. Referable diabetic retinopathy: test performance by input, image-quality group and camera for the selected CNN (EfficientNet-B3) and ViT-B/16.",
                [("AUROC", "auroc", 3, 1), ("Expected calibration error, % (10 equal-mass bins)", "ece", 2, 100)],
                [base, f"{DAG} Fewer than 30 positives: AUROC descriptive only, no CI. " + star + " ECE is shown in percentage points and is imprecise in small groups."])
    write(t12, out); print("wrote", t12.name)
    s3 = build(cells, delta, "tableS3_paper",
               "Table S3. Referable diabetic retinopathy: mean confidence and Brier score by input, image-quality group and camera for the selected CNN (EfficientNet-B3) and ViT-B/16.",
               [("Mean confidence, max(p, 1 - p)", "mean_conf", 3, 1), ("Brier score (x 100)", "brier", 2, 100)],
               [base, star + " Brier score is shown x 100. Mean confidence is near 1 because most images are confidently negative."])
    write(s3, out); print("wrote", s3.name)
    print("saved in", out)


if __name__ == "__main__":
    main()
