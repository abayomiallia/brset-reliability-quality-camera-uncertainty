"""stage4_audit.py - Stage 4, high-confidence error audit: Table 21 and Figure 19, plus the blinded clinician review files.

Model: the 5-seed deep ensemble of the Stage 3 winner. p = mean of the 5 sigmoid outputs. Prediction = (p >= 0.5); confidence = max(p, 1 - p).
A HIGH-CONFIDENCE ERROR is a wrong prediction with confidence above 0.9: a false positive has p > 0.9 and a non-referable eye, a false negative has p < 0.1 and a
referable eye (referable DR = ICDR >= 2). Test split only.

Cause categories (fixed before any error was inspected; automated rules on the label file, mutually exclusive, first match wins). These describe WHERE the
errors occur. They are not clinical causes of the errors, which only an expert review can give.
  false negatives : 1 low image quality (low-quality flag)   2 borderline severity (ICDR = 2)   3 unexplained (ICDR 3 or 4, good quality)
  false positives : 1 low image quality                      2 borderline severity (ICDR = 1)   3 other retinal finding present (any of the 12 non-DR finding labels)
                    4 unexplained (ICDR 0, no other finding, good quality)
Descriptors, counts only: camera, the four quality sub-flags, and ensemble disagreement (max minus min member probability).
For every category the share among the high-confidence errors is shown next to the share among ALL test images of the same true class (positives for false
negatives, negatives for false positives), which shows over-representation. Counts are small, so there are no significance tests.

Clinician review (only if the data licence allows it; see the notes you received from PhysioNet): up to 25 false positives and 25 false negatives drawn at random
(--seed 0), plus the same number of randomly drawn correctly classified images of the same true class (controls), all shuffled together. The review form contains the review number and the image identifier and blank answer columns, nothing else. The key (role error or control, label,
probability, error type, category) is a separate file that must not be given to the reviewer.
Figure 19: a gallery of 12 high-confidence errors (up to 6 false negatives and 6 false positives) chosen at random with categories taken in turn. Panels carry letters, not image
identifiers; the key is in the csv. It is written to your machine only: whether it may be published depends on the PhysioNet reply.
Sensitivity (csv only): the same error counts by category at the validation-fixed 90%-sensitivity threshold, without a confidence filter.

Needs the same environment variables as the rest of the pipeline (BRSET_ROOT, BRSET_LABELS, BRSET_IMGDIR) or --root/--labels/--imgdir.
    !"{sys.executable}" stage4_audit.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4/audit
Writes: stage4_table21_cells.csv, audit_errors_all.csv (every high-confidence error, with category), audit_review_form.csv, audit_review_key.csv,
audit_sensitivity_sens90.csv, stage4_figure19.png/pdf, paper/table21_paper.*
"""
from __future__ import annotations
import argparse, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

import metrics as M
from paper_tables import T, write
from stage4_lib import load_split

OTHER = ["macular_edema", "scar", "nevus", "amd", "vascular_occlusion", "hypertensive_retinopathy", "drusen", "hemorrhage",
         "retinal_detachment", "myopic_fundus", "increased_cup_disc", "other"]
CATS = ["low image quality", "borderline severity", "other retinal finding present", "unexplained"]
SUBS = [("lq_focus", "Focus flag"), ("lq_illum", "Illumination flag"), ("lq_field", "Image field flag"), ("lq_artifact", "Artifact flag")]
CUT, CONF = 0.5, 0.9


def read_labels(a):
    root = a.root or os.environ.get("BRSET_ROOT", "data/brset")
    f = a.labels or os.environ.get("BRSET_LABELS", "labels.csv")
    df = pd.read_csv(Path(root) / f)
    df.columns = [c.strip().lower() for c in df.columns]
    icdr = [c for c in df.columns if "icdr" in c]
    assert icdr, f"no ICDR column in {list(df.columns)}"
    idc = [c for c in df.columns if "image_id" in c][0]
    miss = [c for c in OTHER if c not in df.columns]
    if miss:
        print("WARNING: finding columns missing from the label file and treated as 0:", miss)
        for c in miss:
            df[c] = 0
    df = df.rename(columns={icdr[0]: "icdr", idc: "image_id"}).drop_duplicates("image_id").set_index("image_id")
    return df, Path(root) / (a.imgdir or os.environ.get("BRSET_IMGDIR", "images"))


def categorise(true_pos, low, icdr, other):
    """arrays over images of ONE true class; returns category string array"""
    cat = np.full(len(low), "unexplained", dtype=object)
    if true_pos:                                     # false negatives: quality > borderline (ICDR 2) > unexplained
        cat[icdr == 2] = "borderline severity"
        cat[low == 1] = "low image quality"
    else:                                            # false positives: quality > borderline (ICDR 1) > other finding > unexplained
        cat[other == 1] = "other retinal finding present"
        cat[icdr == 1] = "borderline severity"
        cat[low == 1] = "low image quality"
    return cat


def frame(test, lab, p, members):
    ids = pd.Index(test["image_id"].astype(str)); lab = lab.copy(); lab.index = lab.index.astype(str)
    assert ids.isin(lab.index).all(), "some test images are not in the label file"
    L = lab.loc[ids]
    y = test["y"].astype(int)
    icdr = L["icdr"].values.astype(int)
    assert ((icdr >= 2).astype(int) == y).all(), "ICDR >= 2 does not reproduce the saved labels: check the label file"
    d = pd.DataFrame({"image_id": ids.values, "y": y, "p": p, "low": test["low_quality"].astype(int), "icdr": icdr,
                      "other": (L[OTHER].astype(float).fillna(0).values.max(1) > 0).astype(int),
                      "camera": pd.Series(test["camera_name"]).astype(str).str.strip().str.split().str[0].str.capitalize().values,
                      "range": members.max(0) - members.min(0)})
    for k, _ in SUBS:
        d[k] = test[k].astype(int)
    d["pred"] = (d["p"] >= CUT).astype(int)
    d["conf"] = np.maximum(d["p"], 1 - d["p"])
    d["etype"] = np.where((d["pred"] == 1) & (d["y"] == 0), "FP", np.where((d["pred"] == 0) & (d["y"] == 1), "FN", "correct"))
    d["category"] = ""
    for tp in (True, False):
        m = (d["y"] == int(tp)).values
        d.loc[m, "category"] = categorise(tp, d.loc[m, "low"].values, d.loc[m, "icdr"].values, d.loc[m, "other"].values)
    return d


def tables(d, out):
    (out / "paper").mkdir(parents=True, exist_ok=True)
    he = d[(d["etype"] != "correct") & (d["conf"] > CONF)]
    fn, fp = he[he["etype"] == "FN"], he[he["etype"] == "FP"]
    pos, neg = d[d["y"] == 1], d[d["y"] == 0]
    sets_ = [("FN", fn, pos), ("FP", fp, neg)]
    head = ["", f"False negatives: high-confidence errors (n = {len(fn)})", f"False negatives: all referable images (n = {len(pos)})",
            f"False positives: high-confidence errors (n = {len(fp)})", f"False positives: all non-referable images (n = {len(neg)})"]
    notes = ["Test split, referable diabetic retinopathy (ICDR 2 or higher), 5-seed deep ensemble of EfficientNet-B3 with green-channel input. Prediction: ensemble probability >= 0.5. "
             "High-confidence error: wrong prediction with confidence (the larger of p and 1 - p) above 0.9. Cells are n (% of the column). "
             "The right-hand column of each pair applies the same category rules to all test images of that true class, to show over-representation.",
             "Categories are automated rules on the label file, applied in this order, and describe where the errors occur, not why. "
             "False negatives: low image quality; borderline severity (ICDR 2, the lowest referable grade); unexplained (ICDR 3 or 4 with good image quality). "
             "False positives: low image quality; borderline severity (ICDR 1); other retinal finding present (any of the 12 non-DR finding labels); "
             "unexplained (ICDR 0, no other finding, good quality). Counts are small, so no significance tests are given. "
             "Disagreement: mean of the maximum minus the minimum probability across the 5 ensemble members."]
    t = T("table21_paper", "Table 21. Audit of high-confidence errors: cause categories and descriptors.", head, [4.6, 4.2, 4.2, 4.2, 4.2], notes)
    t.nlabel = 1
    fmt = lambda k, n: f"{k} ({100 * k / n:.1f}%)" if n else f"{k}"
    rows = []
    t.panel("A. Cause category (automated rules, first match)")
    for c in CATS:
        r = [c[0].upper() + c[1:]]
        for (tag, e, ref) in sets_:
            if tag == "FN" and c == "other retinal finding present":
                r += ["not used", "not used"]
            else:
                r += [fmt(int((e["category"] == c).sum()), len(e)), fmt(int((ref["category"] == c).sum()), len(ref))]
            rows.append((tag, c, int((e["category"] == c).sum()), len(e), int((ref["category"] == c).sum()), len(ref)))
        t.add(*r)
    t.panel("B. Descriptors")
    for lab_, f_ in (("Canon camera", lambda x: x["camera"] == "Canon"), ("Nikon camera", lambda x: x["camera"] == "Nikon")) + tuple(
            (nm, (lambda col: (lambda x: x[col] == 1))(k)) for k, nm in SUBS):
        r = [lab_]
        for (tag, e, ref) in sets_:
            r += [fmt(int(f_(e).sum()), len(e)), fmt(int(f_(ref).sum()), len(ref))]
            rows.append((tag, lab_, int(f_(e).sum()), len(e), int(f_(ref).sum()), len(ref)))
        t.add(*r)
    r = ["Mean ensemble disagreement (range of member probabilities)"]
    for (tag, e, ref) in sets_:
        r += [f"{e['range'].mean():.3f}" if len(e) else "n/a", f"{ref['range'].mean():.3f}"]
    t.add(*r)
    write(t, out / "paper")
    pd.DataFrame(rows, columns=["error_type", "item", "n_errors", "n_errors_total", "n_reference", "n_reference_total"]).to_csv(out / "stage4_table21_cells.csv", index=False)
    return fn, fp


def review_files(d, fn, fp, out, seed):
    """errors (up to 25 per type) plus the same number of randomly drawn CORRECTLY classified images of the same true class
    (controls for false negatives: correctly classified referable images; for false positives: correctly classified non-referable images)"""
    rng = np.random.default_rng(seed)
    pick = lambda e, k: e.iloc[np.sort(rng.choice(len(e), min(k, len(e)), replace=False))] if len(e) and k else e.iloc[:0]
    fn_s, fp_s = pick(fn, 25), pick(fp, 25)
    ctl_pos = pick(d[(d["y"] == 1) & (d["etype"] == "correct")], len(fn_s))
    ctl_neg = pick(d[(d["y"] == 0) & (d["etype"] == "correct")], len(fp_s))
    s = pd.concat([fn_s.assign(role="error"), fp_s.assign(role="error"), ctl_pos.assign(role="control"), ctl_neg.assign(role="control")])
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s.insert(0, "review_id", [f"R{i + 1:02d}" for i in range(len(s))])
    s[["review_id", "image_id"]].assign(reviewer_icdr_grade="", reviewer_referable_yes_no="", main_reason_model_may_err="", comments="").to_csv(out / "audit_review_form.csv", index=False)
    s[["review_id", "image_id", "role", "y", "p", "pred", "etype", "category", "icdr", "low", "camera"]].to_csv(out / "audit_review_key.csv", index=False)
    return s


def gallery(d, fn, fp, out, imgdir, seed, ref_size=384):
    from PIL import Image
    rng = np.random.default_rng(seed + 1)
    chosen = []
    for e, n in ((fn, 6), (fp, 6)):
        pools = {c: list(e[e["category"] == c].iloc[rng.permutation((e["category"] == c).sum())].index) for c in CATS}
        got = []
        while len(got) < min(n, len(e)) and any(pools.values()):
            for c in CATS:
                if pools[c] and len(got) < n:
                    got.append(pools[c].pop(0))
        chosen += got
    sel = d.loc[chosen]
    if len(sel) == 0:
        print("no high-confidence errors: Figure 19 not drawn"); return
    cols = 4; rows_ = int(np.ceil(len(sel) / cols))
    fig, ax = plt.subplots(rows_, cols, figsize=(2.6 * cols, 2.9 * rows_))
    ax = np.atleast_2d(ax)
    key = []
    for i, (_, r) in enumerate(sel.iterrows()):
        A = ax.ravel()[i]
        f = next((imgdir / (str(r["image_id"]) + ext) for ext in ("", ".jpg", ".jpeg", ".png") if (imgdir / (str(r["image_id"]) + ext)).is_file()), None)
        if f is not None:
            im = Image.open(f).convert("RGB"); im.thumbnail((ref_size, ref_size)); A.imshow(im)   # keeps the original aspect ratio
        A.axis("off")
        letter = chr(65 + i)
        A.set_title(f"{letter}. {'False negative' if r['etype'] == 'FN' else 'False positive'}, p = {r['p']:.3f}\n{r['category']}", fontsize=7)
        key.append(dict(panel=letter, image_id=r["image_id"], etype=r["etype"], p=r["p"], category=r["category"], icdr=r["icdr"], camera=r["camera"], low=r["low"]))
    for A in ax.ravel()[len(sel):]:
        A.axis("off")
    fig.text(0.01, 0.003, "Test split. Random selection of high-confidence errors (confidence above 0.9), categories taken in turn. p = ensemble probability of referable DR. "
             "Categories are automated rules on the label file.", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage4_figure19.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(key).to_csv(out / "stage4_figure19_key.csv", index=False)


def sensitivity(val, d, lab, out):
    pv, yv = expit(val["det_logit"]).mean(0), val["y"].astype(int)
    thr = M.thr_at_sensitivity(yv, pv, 0.90)
    d = d.copy(); d["pred_s"] = (d["p"] >= thr).astype(int)
    e = d[d["pred_s"] != d["y"]]
    rows = []
    for tag, m in (("FN", (e["y"] == 1)), ("FP", (e["y"] == 0))):
        s = e[m]
        for c in CATS:
            if tag == "FN" and c == "other retinal finding present":
                continue
            rows.append(dict(threshold=thr, error_type=tag, category=c, n=int((s["category"] == c).sum()), total=len(s)))
    pd.DataFrame(rows).to_csv(out / "audit_sensitivity_sens90.csv", index=False)
    return thr, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=None); ap.add_argument("--labels", default=None); ap.add_argument("--imgdir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out or Path(a.stage4) / "audit"); out.mkdir(parents=True, exist_ok=True)
    val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test")
    lab, imgdir = read_labels(a)
    members = expit(test["det_logit"]); p = members.mean(0)
    d = frame(test, lab, p, members)
    print(f"test: {len(d)} images, {int(d['y'].sum())} referable; predictions at p >= {CUT}: {int(d['pred'].sum())} referable")
    print(f"errors at the 0.5 cut-off: {int((d['etype'] == 'FN').sum())} false negatives, {int((d['etype'] == 'FP').sum())} false positives")
    fn, fp = tables(d, out)
    print(f"high-confidence errors (confidence > {CONF}): {len(fn)} false negatives, {len(fp)} false positives")
    for tag, e in (("FN", fn), ("FP", fp)):
        print(f"  {tag}: " + ", ".join(f"{c} {int((e['category'] == c).sum())}" for c in CATS if tag == "FP" or c != "other retinal finding present"))
    he = pd.concat([fn, fp]); he.to_csv(out / "audit_errors_all.csv", index=False)
    s = review_files(d, fn, fp, out, a.seed)
    e_ = s[s["role"] == "error"]; c_ = s[s["role"] == "control"]
    print(f"review form: {len(s)} images = {len(e_)} errors ({int((e_['etype'] == 'FN').sum())} false negatives, {int((e_['etype'] == 'FP').sum())} false positives) "
          f"+ {len(c_)} correctly classified controls ({int((c_['y'] == 1).sum())} referable, {int((c_['y'] == 0).sum())} non-referable), shuffled")
    gallery(d, fn, fp, out, imgdir, a.seed)
    thr, rows = sensitivity(val, d, lab, out)
    print(f"\nsensitivity: errors at the validation-fixed 90%-sensitivity threshold ({thr:.4f}), no confidence filter")
    for r in rows:
        print(f"  {r['error_type']} {r['category']:30s} {r['n']} of {r['total']}")
    print("\nsaved Table 21, audit csv files, review form and key, Figure 19 in", out)
    print("Give the reviewer ONLY audit_review_form.csv. Keep audit_review_key.csv and stage4_figure19_key.csv away from the reviewer.")


if __name__ == "__main__":
    main()
