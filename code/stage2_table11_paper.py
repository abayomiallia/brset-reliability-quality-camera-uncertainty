"""stage2_table11_paper.py - compact, manuscript-ready version of Table 11 (synthetic degradation).

Reads e24_table11_numeric.csv (written by stage2_degrade.py --analysis_only) and writes
  e24_table11_paper.docx   Word table (landscape not needed), ready to paste into the manuscript
  e24_table11_paper.csv    the same cells as text
  e24_table11_paper.md     the same cells as markdown

Layout: three panels (A AUROC, B sensitivity at the validation-fixed 90%-sensitivity threshold, C ECE equal-mass).
Rows: clean and severities 1, 3 and 5 of each degradation (the middle and extreme points of the fixed grid;
all five severities remain in Figure 8 and in e24_table11_numeric.csv). Columns: the four architectures.
Cell = mean over 5 seeds with 95% patient-level cluster-bootstrap CI.

    !"{sys.executable}" stage2_table11_paper.py --out C:/brset_runs/stage2
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["ResNet-50", "DenseNet-121", "EfficientNet-B3", "ViT-B/16"]
PANELS = [("A", "AUROC", "auroc"), ("B", "Sensitivity at the validation-fixed threshold", "sens"), ("C", "ECE (equal-mass, 10 bins)", "ece")]
SEVS = (1, 3, 5)
NAMES = {"blur": "Gaussian blur", "illumination": "Illumination", "noise": "Additive noise"}


def plabel(t, par):
    v = json.loads(par)
    if t == "blur":
        return f"sigma {v} px"
    if t == "noise":
        return f"sigma {v} GL"
    return f"gamma {v[0]}, v {v[1]}"


def build(tab, k):
    d = tab[tab.metric == k]
    rows = []
    def cell(m, cond):
        r = d[(d.model == m) & (d.condition == cond)].iloc[0]
        return f"{r.estimate:.3f} ({r.ci_lo:.3f}, {r.ci_hi:.3f})"
    rows.append(["Clean", ""] + [cell(m, "clean") for m in MODELS])
    for t in NAMES:
        for s in SEVS:
            par = d[(d.model == MODELS[0]) & (d.condition == f"{t}_{s}")].iloc[0].parameter
            rows.append([NAMES[t] if s == SEVS[0] else "", f"S{s}: {plabel(t, par)}"] + [cell(m, f"{t}_{s}") for m in MODELS])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="stage2")
    ap.add_argument("--n_img", type=int, default=2139)
    ap.add_argument("--n_pos", type=int, default=132)
    a = ap.parse_args()
    out = Path(a.out)
    tab = pd.read_csv(out / "e24_table11_numeric.csv")
    npz = out / "e24_bootstrap.npz"
    if npz.exists():
        npos = int(np.load(npz)["npos"])
        if npos != a.n_pos:
            print(f"WARNING: bootstrap file has {npos} positives, caption says {a.n_pos}; use --n_pos {npos}")
    head = ["Degradation", "Severity", *MODELS]
    caption = (f"Table 11. Synthetic degradation summary: performance of the four architectures on the high-quality test images ({a.n_img:,} images, {a.n_pos} referable-DR "
               "positives). Values are means over 5 seeds with 95% patient-level cluster-bootstrap confidence intervals (2,000 replicates). "
               "Sensitivity uses the threshold fixed on the validation set for 90% sensitivity, separately for each seed. "
               "GL = grey levels; v = vignetting strength. S1, S3 and S5 are the first, middle and last severity of the grid fixed before the analysis; all five severities are shown in Figure 8.")
    flat = []
    md = [f"**{caption}**", ""]
    for letter, title, k in PANELS:
        rows = build(tab, k)
        flat.append([f"{letter}. {title}"] + [""] * (len(head) - 1))
        flat += rows
        md += [f"*{letter}. {title}*", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        md += ["| " + " | ".join(r) + " |" for r in rows] + [""]
    pd.DataFrame(flat, columns=head).to_csv(out / "e24_table11_paper.csv", index=False)
    (out / "e24_table11_paper.md").write_text("\n".join(md), encoding="utf-8")

    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Pt, Cm
        doc = Document()
        sec = doc.sections[0]
        sec.left_margin = sec.right_margin = Cm(1.5); sec.top_margin = sec.bottom_margin = Cm(2)
        st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(8)
        p = doc.add_paragraph(); r = p.add_run(caption); r.font.size = Pt(9)
        t = doc.add_table(rows=1 + len(flat), cols=len(head))

        def border(c, **kw):
            tcPr = c._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
            for edge, v in kw.items():
                e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(v)); e.set(qn("w:color"), "000000"); b.append(e)
            tcPr.append(b)

        def put(c, text, bold=False, italic=False, align=None):
            c.text = ""; par = c.paragraphs[0]; run = par.add_run(text); run.bold = bold; run.italic = italic; run.font.size = Pt(8)
            par.paragraph_format.space_after = Pt(0)
            if align:
                par.alignment = align
        for j, h in enumerate(head):
            put(t.rows[0].cells[j], h, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER if j > 1 else None)
            border(t.rows[0].cells[j], top=12, bottom=8)
        for i, r in enumerate(flat, start=1):
            panel = r[1:] == [""] * (len(head) - 1) and r[0][:2] in ("A.", "B.", "C.")
            cells = t.rows[i].cells
            if panel:
                m = cells[0].merge(cells[-1]); put(m, r[0], bold=True)
                border(m, top=4)
            else:
                for j, v in enumerate(r):
                    put(cells[j], v, align=WD_ALIGN_PARAGRAPH.CENTER if j > 1 else None)
        for c in t.rows[-1].cells:
            border(c, bottom=12)
        t.autofit = False
        for row in t.rows:
            for j, w in enumerate((2.6, 3.9, 2.8, 2.8, 2.8, 2.8)):
                row.cells[j].width = Cm(w)
        doc.save(out / "e24_table11_paper.docx")
        print("saved e24_table11_paper.docx, .csv and .md in", out)
    except ImportError:
        print("python-docx is not installed: saved e24_table11_paper.csv and .md only (pip install python-docx for the Word file)")
    print("\n" + "\n".join(md[:16]))


if __name__ == "__main__":
    main()
