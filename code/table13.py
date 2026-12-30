"""table13.py - manuscript-ready Table 13 (E3.3: transform x quality and transform x camera interactions), docx + csv + md.

Reads the files written by stage3_gee.py (nothing is refitted):
    <stage2>/stage3_table13_gee.csv     coefficients, robust SE, odds ratios, Holm p within each family
    <stage2>/stage3_table13_joint.csv   joint Wald tests of the two interaction families
Writes <stage2>/paper/table13_paper.docx/.csv/.md (compact portrait).

Cell = odds ratio (95% CI) and Holm-adjusted p. An odds ratio below 1 means the input loses more than RGB does on low-quality
(or Nikon) images relative to high-quality (or Canon) images.

    !"{sys.executable}" table13.py --stage2 C:/brset_runs/stage2
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np

from paper_tables import T, need, write

INPUT = {"clahe": "CLAHE", "green": "Green channel", "vessel": "Vesselness"}
WIDTHS = [5.0, 3.7, 1.9, 3.7, 1.9]           # cm, portrait A4 with 1.5 cm side margins (18 cm usable; 16.4 used)


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def orcell(r):
    return f"{r['odds_ratio']:.2f} ({r['or_lo']:.2f}, {r['or_hi']:.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2", default="stage2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.stage2) / "paper"
    out.mkdir(parents=True, exist_ok=True)
    c = need(Path(a.stage2) / "stage3_table13_gee.csv", "Table 13")
    j = need(Path(a.stage2) / "stage3_table13_joint.csv", "Table 13 joint tests")
    if c is None or j is None:
        return
    arch = list(dict.fromkeys(c["architecture"]))
    n = c.iloc[0]
    notes = [f"Logistic GEE per architecture (exchangeable working correlation, patient as cluster, robust standard errors) on the correctness of the decision at the "
             f"validation-fixed 90%-sensitivity threshold; {int(n['n_rows']):,} observations (2,442 test images x 4 inputs x 3 seeds) from {int(n['n_patients']):,} patients. "
             "Model terms: input (RGB is the reference), image quality, camera and all two-way interactions. Low quality: at least one unsatisfactory flag. Camera is a proxy for centre.",
             "Odds ratio of the interaction term: below 1 means the input loses more than RGB does on low-quality images (Panel A) or on Nikon images (Panel B), relative to high-quality or Canon images.",
             "Holm: adjusted within each family of three terms and architecture. Joint tests are 3-df Wald tests of each family and are exploratory.",
             "Power is limited in the low-quality group (303 test images, 13 referable-DR positives); wide intervals do not exclude moderate interactions. "
             "The outcome is accuracy at one operating point, which is dominated by negative images (about 94% of the test set), not AUROC."]
    t = T("table13_paper",
          "Table 13. Interaction of input transform with image quality and camera for referable diabetic retinopathy (odds ratios from logistic GEE).",
          ["Interaction term"] + sum([[f"{x}: OR (95% CI)", "Holm p"] for x in arch], []), WIDTHS, notes)
    t.nlabel = 1
    t.portrait = True
    for letter, title, fam, suffix in (("A", "Input x image quality (low vs high)", "transform x quality", "low quality"),
                                       ("B", "Input x camera (Nikon vs Canon)", "transform x camera", "Nikon")):
        t.panel(f"{letter}. {title}")
        for k, lab in INPUT.items():
            row = [f"{lab} x {'low quality' if suffix == 'low quality' else 'Nikon'}"]
            for x in arch:
                r = c[(c["architecture"] == x) & (c["term"] == f"{k} x {suffix}")].iloc[0]
                row += [orcell(r), pfmt(r["p_holm"])]
            t.add(*row)
        row = ["Joint test, chi-square (3 df)"]
        for x in arch:
            r = j[(j["architecture"] == x) & (j["family"] == fam)].iloc[0]
            row += [f"{r['wald_chi2']:.2f}", pfmt(r["p"])]
        t.add(*row)
    write(t, out)
    print("wrote table13_paper in", out)


if __name__ == "__main__":
    main()
