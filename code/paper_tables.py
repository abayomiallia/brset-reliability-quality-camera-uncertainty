"""paper_tables.py - manuscript-ready versions of Tables 3, 5, 6, 7, 8, 9, 10 and S1 (docx + csv + md each).

Reads the numeric files already produced by the analysis scripts (nothing is recomputed):
  <runs>/stage1_table3_numeric.csv, stage1_table3.csv, stage1_pairwise.csv      (table3.py)
  <stage2>/stage2_table5_by_quality.csv, stage2_table6_gaps.csv, stage2_table7_by_flag.csv   (stage2_quality.py)
  <stage2>/e25_table8_within.csv, e25_table9_matrix.csv, e25_table9b_size_matched.csv,
  <stage2>/e25_table10_ece_decomposition.csv                                    (stage2_camera.py)
  results/tableS1_learning_rate_search.csv                                      (--s1)
Cell = estimate (95% CI). All CIs are the patient-level cluster-bootstrap intervals computed upstream.
A table whose source file is missing is skipped with a message.

    !"{sys.executable}" paper_tables.py --runs C:/brset_runs --stage2 C:/brset_runs/stage2 --s1 results/tableS1_learning_rate_search.csv
Writes <stage2>/paper/<name>.docx, .csv, .md
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["ResNet-50", "DenseNet-121", "EfficientNet-B3", "ViT-B/16"]
DAG = "\u2020"      # dagger: descriptive only (fewer than 30 positives)
STAR = "*"


# ------------------------------------------------------------------ helpers
def f(x, nd):
    if x is None or not np.isfinite(x):
        return "n/a"
    r = f"{x:.{nd}f}"
    return r[1:] if r.startswith("-") and float(r) == 0 else r


def cell(est, lo, hi, nd=3, desc=False, mark=""):
    """estimate (lo, hi); descriptive-only cells show the estimate alone with a dagger."""
    if desc:
        return f"{f(est, nd)}{DAG}"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{f(est, nd)} (n/a)"
    return f"{f(est, nd)} ({f(lo, nd)}, {f(hi, nd)}){mark}"


def excl0(lo, hi):
    return STAR if (np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)) else ""


def need(path, what):
    if not Path(path).exists():
        print(f"SKIPPED {what}: {path} not found")
        return None
    return pd.read_csv(path)


class T:
    """name, caption, head, rows, notes; a row is a list of cells, or ('panel', text) / ('sub', text)."""
    def __init__(self, name, caption, head, widths, notes=()):
        self.name, self.caption, self.head, self.widths, self.notes = name, caption, head, widths, list(notes)
        self.rows = []

    def panel(self, text): self.rows.append(("panel", text))
    def sub(self, text): self.rows.append(("sub", text))
    def add(self, *r): self.rows.append(list(r))


def write(t: T, out: Path):
    t.landscape = t.name != "tableS1_paper" and not getattr(t, "portrait", False)   # portrait: set t.portrait = True (table12.py)
    n = len(t.head)
    flat = []
    for r in t.rows:
        flat.append([r[1]] + [""] * (n - 1) if isinstance(r, tuple) else r)
    pd.DataFrame(flat, columns=t.head).to_csv(out / f"{t.name}.csv", index=False)
    md = [f"**{t.caption}**", "", "| " + " | ".join(t.head) + " |", "|" + "---|" * n]
    for r in t.rows:
        if isinstance(r, tuple):
            md.append("| " + ("*" if r[0] == "sub" else "**") + r[1] + ("*" if r[0] == "sub" else "**") + " |" + " |" * (n - 1))
        else:
            md.append("| " + " | ".join(r) + " |")
    md += [""] + t.notes
    (out / f"{t.name}.md").write_text("\n".join(md), encoding="utf-8")
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Cm, Pt
    except ImportError:
        print(f"{t.name}: python-docx missing, wrote csv and md only")
        return
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(1.5); sec.top_margin = sec.bottom_margin = Cm(2)
    wid = list(t.widths)
    if getattr(t, "landscape", False):                       # wide cells: landscape page, columns stretched to the usable width
        from docx.enum.section import WD_ORIENT
        sec.orientation = WD_ORIENT.LANDSCAPE; sec.page_width, sec.page_height = sec.page_height, sec.page_width
        k = (sec.page_width.cm - 3.0) / sum(wid); wid = [w * k for w in wid]
    doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(8)
    p = doc.add_paragraph(); p.add_run(t.caption).font.size = Pt(9)
    tb = doc.add_table(rows=1 + len(t.rows), cols=n)

    def border(c, **kw):
        pr = c._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
        for edge, v in kw.items():
            e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(v)); e.set(qn("w:color"), "000000"); b.append(e)
        pr.append(b)

    def put(c, text, bold=False, italic=False, center=False):
        c.text = ""; par = c.paragraphs[0]; run = par.add_run(text); run.bold = bold; run.italic = italic; run.font.size = Pt(8)
        par.paragraph_format.space_after = Pt(0)
        if center:
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for j, h in enumerate(t.head):
        put(tb.rows[0].cells[j], h, bold=True, center=j >= getattr(t, "nlabel", 1))
        border(tb.rows[0].cells[j], top=12, bottom=8)
    for i, r in enumerate(t.rows, start=1):
        cells = tb.rows[i].cells
        if isinstance(r, tuple):
            m = cells[0].merge(cells[-1]); put(m, r[1], bold=r[0] == "panel", italic=r[0] == "sub")
            if r[0] == "panel":
                border(m, top=4)
        else:
            for j, v in enumerate(r):
                put(cells[j], v, center=j >= getattr(t, "nlabel", 1))
    for c in tb.rows[-1].cells:
        border(c, bottom=12)
    tb.autofit = False
    for row in tb.rows:
        for j, w in enumerate(wid):
            row.cells[j].width = Cm(w)
    for ln in t.notes:
        q = doc.add_paragraph(); q.add_run(ln).font.size = Pt(8)
    doc.save(out / f"{t.name}.docx")


def counts(stage2):
    d = need(Path(stage2) / "stage2_table5_by_quality.csv", "test-set counts")
    if d is None:
        return None
    d = d[d.model == d.model.iloc[0]].drop_duplicates("group").set_index("group")
    return d[["images", "patients", "positives"]].astype(int).to_dict("index")


# ------------------------------------------------------------------ Table 3
def table3(runs, stage2, out):
    d = need(Path(runs) / "stage1_table3_numeric.csv", "Table 3")
    if d is None:
        return
    ex = pd.read_csv(Path(runs) / "stage1_table3.csv", index_col=0) if (Path(runs) / "stage1_table3.csv").exists() else None
    c = counts(stage2)
    n_txt = (f" ({c['all']['images']:,} images, {c['all']['patients']:,} patients, {c['all']['positives']} positives)" if c else "")
    t = T("table3_paper", "Table 3. Main baseline results for referable diabetic retinopathy (ICDR grade 2 or higher) on the held-out test set" + n_txt +
          ". Values are means over 5 seeds with 95% patient-level cluster-bootstrap confidence intervals (2,000 replicates; the same patient resample is used for all models, "
          "and metrics are averaged over the 5 seeds in each replicate). Sensitivity, specificity, PPV and macro-F1 use the threshold fixed on the validation set for 90% sensitivity, separately for each seed. "
          "ECE uses 10 equal-mass bins.", ["Metric", *MODELS], [4.6, 3.4, 3.4, 3.4, 3.4])
    rows = [("AUROC", "auroc", 3), ("AUPRC", "auprc", 3), ("Sensitivity", "sens", 3), ("Specificity", "spec", 3),
            ("PPV", "ppv", 3), ("Macro-F1", "macro_f1", 3), ("Brier score", "brier", 4), ("ECE", "ece", 4)]
    for lab, k, nd in rows:
        r = [lab]
        for m in MODELS:
            x = d[(d.model == m) & (d.metric == k)].iloc[0]
            r.append(cell(x.mean_over_seeds, x.ci_lo, x.ci_hi, nd))
        t.add(*r)
    if ex is not None:
        t.add("Parameters (millions)", *[f"{ex.loc[m, 'parameters_M']:.1f}" if m in ex.index else "n/a" for m in MODELS])
        t.add("Training time, 5 seeds (GPU-hours)", *[f"{ex.loc[m, 'gpu_hours_5_seeds']:.2f}" if m in ex.index else "n/a" for m in MODELS])
    pw = Path(runs) / "stage1_pairwise.csv"
    if pw.exists():
        p = pd.read_csv(pw)
        for k in ("auroc", "auprc"):
            s = p[(p.metric == k) & (p.p_holm < 0.05)]
            txt = "; ".join(f"{r.model_a} minus {r.model_b} {r.diff_a_minus_b:+.3f} (95% CI {r.ci_lo:+.3f}, {r.ci_hi:+.3f})" for r in s.itertuples()) or "none"
            t.notes.append(f"Paired {k.upper()} differences with Holm-adjusted p < 0.05: {txt}.")
    write(t, out); print("wrote", t.name)


# ------------------------------------------------------------------ Table 5 and 7
def quality_panels(t, d, groups, group_label, metrics, with_ref=None):
    for letter, (title, k, nd) in zip("ABCDEFGH", metrics):
        t.panel(f"{letter}. {title}")
        for g in groups:
            r = [group_label(g)]
            for m in MODELS:
                x = d[(d.model == m) & (d.group == g) & (d.metric == k)].iloc[0]
                r.append(cell(x.estimate, x.ci_lo, x.ci_hi, nd, desc=bool(x.descriptive_only)))
            t.add(*r)


def table5(stage2, out):
    d = need(Path(stage2) / "stage2_table5_by_quality.csv", "Table 5")
    if d is None:
        return
    c = counts(stage2)
    lab = {"all": "All images", "high quality": "High quality", "low quality": "Low quality"}
    t = T("table5_paper", "Table 5. Test performance by image-quality group. Values are means over 5 seeds with 95% patient-level cluster-bootstrap confidence intervals. "
          "Sensitivity and specificity use the validation-fixed 90%-sensitivity threshold. ECE uses 10 equal-mass bins.", ["Image group (images / positives)", *MODELS], [4.6, 3.4, 3.4, 3.4, 3.4],
          [f"{DAG} Fewer than 30 positive images in the group: the estimate is descriptive and no confidence interval is given."])
    quality_panels(t, d, ["all", "high quality", "low quality"], lambda g: f"{lab[g]} ({c[g]['images']:,} / {c[g]['positives']})",
                   [("AUROC", "auroc", 3), ("AUPRC", "auprc", 3), ("Sensitivity", "sens", 3), ("Specificity", "spec", 3), ("ECE", "ece", 4)])
    write(t, out); print("wrote", t.name)


def table7(stage2, out):
    d = need(Path(stage2) / "stage2_table7_by_flag.csv", "Table 7")
    c5 = need(Path(stage2) / "stage2_table5_by_quality.csv", "Table 7 reference rows")
    if d is None or c5 is None:
        return
    d = pd.concat([d, c5[c5.group == "high quality"]], ignore_index=True)
    info = d[d.model == MODELS[0]].drop_duplicates("group").set_index("group")
    flags = ["flag: focus", "flag: illumination", "flag: image field", "flag: artifacts"]
    names = {"flag: focus": "Focus", "flag: illumination": "Illumination", "flag: image field": "Image field", "flag: artifacts": "Artifacts",
             "high quality": "High quality (reference)"}
    groups = ["high quality"] + [g for g in flags if g in info.index]
    t = T("table7_paper", "Table 7. Test performance by individual image-quality flag. Each flag is compared with the high-quality images; an image can carry more than one flag, so the flag groups overlap. "
          "Values are means over 5 seeds with 95% patient-level cluster-bootstrap confidence intervals. Sensitivity and specificity use the validation-fixed 90%-sensitivity threshold. ECE uses 10 equal-mass bins.",
          ["Flag (images / positives)", *MODELS], [4.6, 3.4, 3.4, 3.4, 3.4],
          [f"{DAG} Fewer than 30 positive images in the group: the estimate is descriptive and no confidence interval is given."])
    quality_panels(t, d, groups, lambda g: f"{names[g]} ({int(info.loc[g, 'images']):,} / {int(info.loc[g, 'positives'])})",
                   [("AUROC", "auroc", 3), ("AUPRC", "auprc", 3), ("Sensitivity", "sens", 3), ("Specificity", "spec", 3), ("ECE", "ece", 4)])
    write(t, out); print("wrote", t.name)


# ------------------------------------------------------------------ Table 6
def table6(stage2, out):
    d = need(Path(stage2) / "stage2_table6_gaps.csv", "Table 6")
    if d is None:
        return
    c = counts(stage2)
    comps = [("low quality minus high quality", "Raw gap"), ("low adjusted: camera minus high quality", "Adjusted for camera mix"),
             ("low adjusted: prevalence minus high quality", "Adjusted for prevalence"), ("low adjusted: both minus high quality", "Adjusted for camera mix and prevalence")]
    n_txt = f" ({c['low quality']['images']} low-quality images with {c['low quality']['positives']} positives; {c['high quality']['images']:,} high-quality images with {c['high quality']['positives']} positives)" if c else ""
    t = T("table6_paper", "Table 6. Low-quality minus high-quality performance gaps" + n_txt + ". Negative AUROC, AUPRC and sensitivity gaps mean worse performance on low-quality images; a positive ECE gap means worse calibration. "
          "The adjusted rows reweight the low-quality images so that their camera mix, their referable-DR prevalence, or both match the high-quality images. "
          "Values are means over 5 seeds with 95% patient-level cluster-bootstrap confidence intervals of the difference.", ["Gap (low minus high)", *MODELS], [4.6, 3.4, 3.4, 3.4, 3.4],
          [f"{DAG} Fewer than 30 positive low-quality images: the gap is descriptive and no confidence interval is given.",
           "Adjusted gaps are exploratory; reweighting shrinks the effective sample size of the low-quality group, so their intervals are wider."])
    mets = [("AUROC gap", "auroc", 3), ("AUPRC gap", "auprc", 3), ("Sensitivity gap", "sens", 3), ("ECE gap", "ece", 4)]
    for letter, (title, k, nd) in zip("ABCD", mets):
        t.panel(f"{letter}. {title}")
        for key, lab in comps:
            r = [lab]
            for m in MODELS:
                x = d[(d.model == m) & (d.comparison == key) & (d.metric == k)].iloc[0]
                r.append(cell(x.gap, x.ci_lo, x.ci_hi, nd, desc=bool(x.descriptive_only)))
            t.add(*r)
    write(t, out); print("wrote", t.name)


# ------------------------------------------------------------------ Table 8
def table8(stage2, out):
    d = need(Path(stage2) / "e25_table8_within.csv", "Table 8")
    if d is None:
        return
    t = T("table8_paper", "Table 8. Within-camera performance: models trained on a single camera and tested on the same camera, compared with models trained on both cameras (pooled), "
          "on the same test images. Values are means over 5 seeds with 95% patient-level cluster-bootstrap confidence intervals. Sensitivity uses the validation-fixed 90%-sensitivity threshold "
          "(fixed on the validation images of the training camera for single-camera models). ECE uses 10 equal-mass bins. Camera is a proxy for acquisition centre.",
          ["Model", "Trained on", "AUROC", "AUPRC", "Sensitivity", "ECE"], [3.0, 2.6, 3.2, 3.2, 3.2, 3.2],
          ["Pooled = trained on both cameras (the Stage 1 models). Single-camera models were trained and checkpoint-selected on that camera only."])
    t.nlabel = 2
    for letter, cam in zip("AB", ["Canon", "Nikon"]):
        s = d[d.test_camera == cam]
        t.panel(f"{letter}. Tested on {cam} ({int(s.n_img.iloc[0]):,} images, {int(s.n_pos.iloc[0])} positives)")
        for m in MODELS:
            for tr, lab in ((cam, f"{cam} only"), ("pooled", "Both cameras")):
                x = s[(s.model == m) & (s.trained_on == tr)].iloc[0]
                t.add(m if tr == cam else "", lab, cell(x.auroc, x.auroc_lo, x.auroc_hi), cell(x.auprc, x.auprc_lo, x.auprc_hi),
                      cell(x.sens, x.sens_lo, x.sens_hi), cell(x.ece, x.ece_lo, x.ece_hi, 4))
    write(t, out); print("wrote", t.name)


# ------------------------------------------------------------------ Table 9
def table9(stage2, out):
    d = need(Path(stage2) / "e25_table9_matrix.csv", "Table 9")
    if d is None:
        return
    b = need(Path(stage2) / "e25_table9b_size_matched.csv", "Table 9 equal-size panel")
    t = T("table9_paper", "Table 9. Cross-camera transfer. AUROC of each model on the test images of one camera, and the change relative to the reference model (difference in AUROC, sensitivity and ECE, "
          "each computed on the same test images). Panels A and B: the reference is the model trained on the same camera. Panel C: equal training size, the reference is the model of the same training size "
          "tested on its own camera. Values are means over 5 seeds; 95% patient-level cluster-bootstrap confidence intervals in parentheses.",
          ["Model", "Trained on", "AUROC", "Change in AUROC", "Change in sensitivity", "Change in ECE"], [3.0, 2.8, 3.1, 3.1, 3.1, 3.1],
          [f"{STAR} The 95% interval of the change excludes zero (not adjusted for multiplicity).",
           "Pooled = trained on both cameras. Equal size = Canon training and validation sets replaced by a random patient-level subsample matched to the Nikon sets in images and positives (new subsample for each seed). "
           "Camera is a proxy for acquisition centre; the transfer penalty may reflect centre, population and protocol as well as the camera."])
    t.nlabel = 2

    def dcells(x):
        return [cell(x.auroc, x.auroc_lo, x.auroc_hi),
                cell(x.d_auroc, x.d_auroc_lo, x.d_auroc_hi, 3, mark=excl0(x.d_auroc_lo, x.d_auroc_hi)),
                cell(x.d_sens, x.d_sens_lo, x.d_sens_hi, 3, mark=excl0(x.d_sens_lo, x.d_sens_hi)),
                cell(x.d_ece, x.d_ece_lo, x.d_ece_hi, 4, mark=excl0(x.d_ece_lo, x.d_ece_hi))]

    for letter, cam, other in (("A", "Canon", "Nikon"), ("B", "Nikon", "Canon")):
        s = d[d.test_camera == cam]
        t.panel(f"{letter}. Tested on {cam} ({int(s.n_img.iloc[0]):,} images, {int(s.n_pos.iloc[0])} positives)")
        for m in MODELS:
            for tr, lab in ((cam, f"{cam} (reference)"), (other, f"{other} only"), ("pooled", "Both cameras")):
                x = s[(s.model == m) & (s.trained_on == tr)].iloc[0]
                cs = dcells(x)
                if tr == cam:
                    cs[1:] = ["reference", "reference", "reference"]
                t.add(m if tr == cam else "", lab, *cs)
    if b is not None:
        t.panel("C. Equal training size")
        for m in MODELS:
            x = b[(b.model == m) & (b.trained_on == "Nikon") & (b.test_camera == "Canon") & b.kind.str.startswith("cross")].iloc[0]
            t.add(m, "Nikon, tested on Canon", *dcells(x))
            x = b[(b.model == m) & (b.trained_on == "CanonMatched") & (b.test_camera == "Nikon") & b.kind.str.startswith("cross")].iloc[0]
            t.add("", "Canon (size-matched), tested on Nikon", *dcells(x))
    write(t, out); print("wrote", t.name)


# ------------------------------------------------------------------ Table 10
def table10(stage2, out):
    d = need(Path(stage2) / "e25_table10_ece_decomposition.csv", "Table 10")
    if d is None:
        return
    fs = d[d.design == "full size"]
    pv = (f"Training prevalence: Canon {100 * fs[fs.direction == 'Canon to Nikon'].prev_source_train.iloc[0]:.1f}%, Nikon {100 * fs[fs.direction == 'Nikon to Canon'].prev_source_train.iloc[0]:.1f}%; "
          f"test prevalence: Nikon {100 * fs[fs.direction == 'Canon to Nikon'].prev_target_test.iloc[0]:.1f}%, Canon {100 * fs[fs.direction == 'Nikon to Canon'].prev_target_test.iloc[0]:.1f}%.")
    t = T("table10_paper", "Table 10. Decomposition of the calibration (ECE) change under camera transfer into a prior-shift part and a residual part. "
          "Within-camera = ECE of the reference model on the target camera; raw cross-camera = ECE of the transferred model; after prior-shift correction = ECE after adding the log-odds difference between the target-camera "
          "prevalence (training and validation labels) and the source training prevalence; after intercept refit = ECE after refitting only the intercept on the target-camera validation images. "
          "Prior-shift part = raw cross-camera ECE minus ECE after prior-shift correction. Values are means over 5 seeds with 95% patient-level cluster-bootstrap confidence intervals (ECE, 10 equal-mass bins).",
          ["Model", "Within-camera ECE", "Raw cross-camera ECE", "After prior-shift correction", "After intercept refit", "Prior-shift part"], [3.0, 3.2, 3.2, 3.2, 3.2, 3.0],
          [pv, "No target-camera test labels are used for the corrections. A negative prior-shift part means that the prior-shift correction increased the ECE; the intercept refit removes any global offset in the logits. "
           "Equal size: the Canon source model was trained on a patient-level subsample matched to the Nikon training set; the within-camera reference is the Nikon-trained model on Nikon (Canon to Nikon) "
           "or the size-matched Canon model on Canon (Nikon to Canon)."])
    for letter, design in zip("AB", ["full size", "equal size"]):
        s = d[d.design == design]
        if s.empty:
            continue
        t.panel(f"{letter}. {design.capitalize()}")
        for direction in s.direction.drop_duplicates():
            t.sub(direction)
            for m in MODELS:
                x = s[(s.direction == direction) & (s.model == m)].iloc[0]
                t.add(m, cell(x.ece_within, x.ece_within_lo, x.ece_within_hi, 4), cell(x.ece_cross_raw, x.ece_cross_raw_lo, x.ece_cross_raw_hi, 4),
                      cell(x.ece_after_prior_shift, x.ece_after_prior_shift_lo, x.ece_after_prior_shift_hi, 4),
                      cell(x.ece_after_intercept_fit, x.ece_after_intercept_fit_lo, x.ece_after_intercept_fit_hi, 4),
                      cell(x.prior_shift_part, x.prior_shift_part_lo, x.prior_shift_part_hi, 4))
    write(t, out); print("wrote", t.name)


# ------------------------------------------------------------------ Table S1
def tableS1(path, out):
    d = need(path, "Table S1")
    if d is None:
        return
    t = T("tableS1_paper", "Table S1. Learning-rate search on the validation set (seed 0 only, referable DR, main split). For each architecture the validation AUPRC of the best epoch is shown for each rate of the grid. "
          "The selected rate is the one used for all five seeds of that architecture.", ["Architecture", "Learning rate", "Best validation AUPRC", "Difference from default rate", "Selected"],
          [3.2, 2.8, 3.6, 3.8, 2.4])
    t.nlabel = 2
    edge = []
    for a in d.architecture.drop_duplicates():
        s = d[d.architecture == a].copy()
        s["lr"] = s.learning_rate.astype(float)
        dflt = s.default_rate.iloc[0]
        for i, r in enumerate(s.sort_values("lr").itertuples()):
            t.add(a if i == 0 else "", f"{r.lr:.0e}".replace("e-0", "e-"), f"{r.best_val_auprc_seed0:.4f}",
                  "default" if abs(r.lr - float(dflt)) < 1e-12 else f"{r.gain_vs_default:+.4f}", "Yes" if r.selected else "")
        sel = s[s.selected.astype(str).str.lower() == "true"].lr.iloc[0]
        if sel in (s.lr.min(), s.lr.max()):
            edge.append(f"{a} ({'lowest' if sel == s.lr.min() else 'highest'} rate)")
    t.notes.append("The default rate was 1e-4 (5e-5 for ViT-B/16). Single seed, so the differences between rates are indicative only.")
    if edge:
        t.notes.append("The selected rate lies at the edge of the grid for: " + ", ".join(edge) + "; a better rate outside the grid cannot be excluded.")
    write(t, out); print("wrote", t.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--stage2", default="stage2")
    ap.add_argument("--s1", default="results/tableS1_learning_rate_search.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.stage2) / "paper"
    out.mkdir(parents=True, exist_ok=True)
    table3(a.runs, a.stage2, out)
    tableS1(a.s1, out)
    table5(a.stage2, out); table6(a.stage2, out); table7(a.stage2, out)
    table8(a.stage2, out); table9(a.stage2, out); table10(a.stage2, out)
    print("\nTables 4 and S2 are not built here: their source analyses (per-finding multi-label runs, split-sensitivity runs) are not in the pipeline yet.")
    print("saved in", out)


if __name__ == "__main__":
    main()
