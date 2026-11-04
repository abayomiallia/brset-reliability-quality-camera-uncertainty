"""stage0_tables.py - Stage 0 outputs: Table 1, Table 2, Figure 1 (flow), Figure 2 (prevalence by camera).

Counts only: no model is involved. Reads the labels file and the saved split file.

    !"{sys.executable}" stage0_tables.py --out C:/brset_runs/stage0

Environment variables used (same as the rest of the pipeline): BRSET_ROOT, BRSET_LABELS.
Definitions (identical to data.py): low quality = any of focus / illumination / image_field / artifacts != 1;
referable DR = DR_ICDR >= 2; any DR = DR_ICDR >= 1.
Coding verified against the PhysioNet data dictionary: patient_sex 1 = male, 2 = female; exam_eye 1 = right,
2 = left; quality flags 1 = normal, 2 = abnormal; DR_ICDR 0 none ... 4 PDR.
"""
from __future__ import annotations
import argparse, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

FINDINGS = ["diabetic_retinopathy", "macular_edema", "scar", "nevus", "amd", "vascular_occlusion",
            "hypertensive_retinopathy", "drusen", "hemorrhage", "retinal_detachment",
            "myopic_fundus", "increased_cup_disc", "other"]
FLAGS = ["focus", "illumination", "image_field", "artifacts"]
MIN_POS = 30            # strata with fewer positives are descriptive only (protocol rule)
CAM_COL = {"Canon CR": "#0072B2", "Nikon NF5050": "#D55E00"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def load(a):
    df = pd.read_csv(Path(a.root) / a.labels)
    df.columns = [c.strip().lower() for c in df.columns]
    if "drusens" in df.columns:
        df = df.rename(columns={"drusens": "drusen"})
    sp = pd.read_csv(a.split_file)
    df = df.merge(sp, on="patient_id", how="left")
    assert df["split"].notna().all(), "some patients have no split"
    assert (df.groupby("patient_id")["split"].nunique() == 1).all(), "patient leakage across splits"
    for f in FLAGS:
        df[f"lq_{f}"] = (df[f] != 1).astype(int)
    df["low_quality"] = df[[f"lq_{f}" for f in FLAGS]].max(axis=1)
    df["referable_dr"] = (df["dr_icdr"] >= 2).astype(int)
    df["any_dr"] = (df["dr_icdr"] >= 1).astype(int)
    df["camera_name"] = df["camera"].astype(str).str.strip().str.replace("NIKON", "Nikon", regex=False)
    return df


def npct(x):
    x = np.asarray(x)
    return f"{int(x.sum()):,} ({100 * x.mean():.1f}%)"


# ------------------------------------------------------------------ Table 1
def table1(df):
    groups = {"Train": df[df.split == "train"], "Validation": df[df.split == "val"],
              "Test": df[df.split == "test"], "All": df}
    pat = df.sort_values("image_id").groupby("patient_id").first()
    patg = {"Train": pat[pat.split == "train"], "Validation": pat[pat.split == "val"],
            "Test": pat[pat.split == "test"], "All": pat}
    rows = []

    def add(name, fn, src="img"):
        rows.append({"Characteristic": name,
                     **{g: fn((groups if src == "img" else patg)[g]) for g in groups}})

    add("Images, n", lambda d: f"{len(d):,}")
    add("Patients, n", lambda d: f"{d['patient_id'].nunique():,}" if "patient_id" in d else f"{len(d):,}")
    add("Age in years, mean (SD) [patient level]", lambda d: f"{d.patient_age.mean():.1f} ({d.patient_age.std():.1f})", "pat")
    add("Age missing, n [patient level]", lambda d: f"{int(d.patient_age.isna().sum())}", "pat")
    add("Female, n (%) [patient level]", lambda d: npct(d.patient_sex == 2), "pat")
    add("Right eye, n (%)", lambda d: npct(d.exam_eye == 1))
    for cam in sorted(df.camera_name.unique()):
        add(f"Camera: {cam}, n (%)", lambda d, c=cam: npct(d.camera_name == c))
    if "diabetes" in df:
        add("Diabetes recorded as yes, n (%)", lambda d: npct(d.diabetes.astype(str).str.lower() == "yes"))
    for g in range(5):
        add(f"ICDR grade {g}, n (%)", lambda d, g=g: npct(d.dr_icdr == g))
    add("Referable DR (ICDR >= 2), n (%)", lambda d: npct(d.referable_dr))
    add("Any DR (ICDR >= 1), n (%)", lambda d: npct(d.any_dr))
    add("Low quality (any flag unsatisfactory), n (%)", lambda d: npct(d.low_quality))
    for f in FLAGS:
        add(f"  unsatisfactory {f}, n (%)", lambda d, f=f: npct(d[f"lq_{f}"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Table 2
def strata(d):
    out = {"all": d, "high quality": d[d.low_quality == 0], "low quality": d[d.low_quality == 1]}
    for cam in sorted(d.camera_name.unique()):
        c = d[d.camera_name == cam]
        out[cam] = c
        out[f"{cam}, high quality"] = c[c.low_quality == 0]
        out[f"{cam}, low quality"] = c[c.low_quality == 1]
    return out


def table2(df):
    labels = ["referable_dr", "any_dr"] + [f for f in FINDINGS if f in df.columns]
    rows = []
    for split in ("train", "val", "test"):
        for sname, d in strata(df[df.split == split]).items():
            for lab in labels:
                n_pos = int(d[lab].sum())
                rows.append(dict(split=split, stratum=sname, label=lab, n_images=len(d), n_patients=d.patient_id.nunique(),
                                 n_pos=n_pos, prevalence=n_pos / len(d) if len(d) else np.nan,
                                 descriptive_only=n_pos < MIN_POS))
    return pd.DataFrame(rows), labels


def wide(long, split, labels):
    t = long[long.split == split].copy()
    t["cell"] = t.n_pos.astype(str) + np.where(t.descriptive_only, "*", "")
    w = t.pivot(index="label", columns="stratum", values="cell").reindex(labels)
    cols = [c for c in ["all", "high quality", "low quality"] if c in w] + [c for c in w if c not in ("all", "high quality", "low quality")]
    imgs = t.drop_duplicates("stratum").set_index("stratum").n_images
    w = w[cols]
    w.loc["(images in stratum)"] = [str(imgs[c]) for c in cols]
    return w


# ------------------------------------------------------------------ Figure 2 (confounding map)
def boot_prev(df, mask_col, camera, outcome, n_boot=2000, seed=0):
    d = df[df.camera_name == camera]
    g = d.groupby("patient_id")[outcome].agg(["sum", "count"])
    num, den = g["sum"].values.astype(float), g["count"].values.astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    est = num.sum() / den.sum()
    bs = num[idx].sum(1) / den[idx].sum(1)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(den.sum())


def figure2(df, out):
    cams = sorted(df.camera_name.unique())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1, 2.2]})
    for i, cam in enumerate(cams):
        e, lo, hi, n = boot_prev(df, None, cam, "referable_dr")
        ax1.bar(i, 100 * e, color=CAM_COL.get(cam, "grey"), width=0.6)
        ax1.errorbar(i, 100 * e, yerr=[[100 * (e - lo)], [100 * (hi - e)]], color="black", capsize=3, lw=1)
        ax1.text(i, 100 * hi + 0.3, f"n={n:,}", ha="center", fontsize=7.5)
    ax1.set_xticks(range(len(cams))); ax1.set_xticklabels(cams)
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.12)
    ax1.set_ylabel("Prevalence (%)"); ax1.set_title("Referable DR")
    outs = [("low_quality", "Any low\nquality"), ("lq_focus", "Focus"), ("lq_illumination", "Illumination"),
            ("lq_image_field", "Image field"), ("lq_artifacts", "Artifacts")]
    w = 0.38
    for i, cam in enumerate(cams):
        for j, (col, _) in enumerate(outs):
            e, lo, hi, _ = boot_prev(df, None, cam, col)
            x = j + (i - 0.5) * w
            ax2.bar(x, 100 * e, width=w, color=CAM_COL.get(cam, "grey"), label=cam if j == 0 else None)
            ax2.errorbar(x, 100 * e, yerr=[[100 * (e - lo)], [100 * (hi - e)]], color="black", capsize=2, lw=0.9)
    ax2.set_xticks(range(len(outs))); ax2.set_xticklabels([o[1] for o in outs])
    ax2.set_ylabel("Prevalence (%)"); ax2.set_title("Unsatisfactory image quality")
    ax2.legend(frameon=False, loc="upper right")
    for ax, t in ((ax1, "a"), (ax2, "b")):
        ax.text(-0.14, 1.05, t, transform=ax.transAxes, fontsize=11, fontweight="bold")
    fig.text(0.5, -0.04, "All 16,266 images; error bars: 95% CI from a patient-level bootstrap (2,000 resamples).",
             ha="center", fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure2_prevalence_by_camera.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 1 (study flow)
def box(ax, x, y, w, h, text, fc="#F2F2F2", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec="#333333", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1))


def figure1(df, out):
    sp = {s: (len(df[df.split == s]), df[df.split == s].patient_id.nunique()) for s in ("train", "val", "test")}
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.12, 0.89, 0.76, 0.09, f"BRSET: {len(df):,} fundus photographs, {df.patient_id.nunique():,} patients, "
        f"{df.camera_name.nunique()} cameras\nReferable DR (ICDR \u2265 2) primary task; image-quality flags and camera recorded",
        fc="#DCE9F5", bold=False)
    arrow(ax, 0.5, 0.89, 0.5, 0.835)
    box(ax, 0.12, 0.745, 0.76, 0.09, "Patient-level split, iteratively stratified on findings, DR, quality and camera\n"
        "One fixed split (seed 42), 70 / 15 / 15; two extra splits only for a sensitivity check")
    for k, (name, x) in enumerate((("Train", 0.06), ("Validation", 0.38), ("Test", 0.70))):
        key = ("train", "val", "test")[k]
        arrow(ax, x + 0.12, 0.735, x + 0.12, 0.702)            # straight down from the split box to each subset
        box(ax, x, 0.60, 0.24, 0.09, f"{name}\n{sp[key][0]:,} images, {sp[key][1]:,} patients", fc="#EAF4EA")
        ax.plot([x + 0.12, x + 0.12], [0.59, 0.565], color="#333333", lw=1)   # all three subsets feed the stages
    ax.plot([0.18, 0.82], [0.565, 0.565], color="#333333", lw=1)
    ax.text(0.5, 0.012, "Thresholds and temperature are fixed on validation; the test set is used for reporting only.",
            ha="center", fontsize=7.5, style="italic")
    stages = [
        ("Stage 1  Baselines", "ResNet-50, DenseNet-121, EfficientNet-B3, ViT-B/16; 5 seeds each; learning rate chosen on validation\n"
                               "Secondary: any DR, multi-label findings, two alternative splits"),
        ("Stage 2  Image quality and camera", "Performance, calibration and confidence by quality group and camera; synthetic degradation"),
        ("Stage 3  Preprocessing", "RGB, CLAHE, green channel, vessel enhancement; two architectures; quality \u00d7 camera interactions"),
        ("Stage 4  Uncertainty", "Entropy, MC dropout, deep ensemble, mutual information; risk\u2013coverage, referral,\n"
                                 "recalibration, quality-conditional conformal prediction"),
    ]
    y = 0.43
    arrow(ax, 0.5, 0.565, 0.5, y + 0.105)
    for i, (title, body) in enumerate(stages):
        box(ax, 0.06, y, 0.88, 0.095, f"{title}\n{body}", fc="#FFF4D6", fs=7.8)
        if i < len(stages) - 1:
            arrow(ax, 0.5, y, 0.5, y - 0.03)
        y -= 0.125
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure1_flow.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BRSET_ROOT", "data/brset"))
    ap.add_argument("--labels", default=os.environ.get("BRSET_LABELS", "labels.csv"))
    ap.add_argument("--split_file", default="splits/split_seed42.csv")
    ap.add_argument("--out", default="stage0")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load(a)

    # ---- integrity checks (E0.1 / E0.2 style)
    cams_per_patient = df.groupby("patient_id").camera_name.nunique()
    print(f"patients imaged with more than one camera: {(cams_per_patient > 1).sum()} of {len(cams_per_patient):,}")
    print("images per camera:", df.camera_name.value_counts().to_dict())
    if "quality" in df.columns:
        print("\nlabels-file 'quality' column vs our low_quality definition (rows: low_quality, columns: quality):")
        print(pd.crosstab(df.low_quality, df.quality))
    print("\nlow quality by camera (%):")
    print((100 * df.groupby("camera_name").low_quality.mean()).round(1).to_string())
    print("referable DR by camera (%):")
    print((100 * df.groupby("camera_name").referable_dr.mean()).round(1).to_string())

    t1 = table1(df)
    t1.to_csv(out / "table1_dataset_characteristics.csv", index=False)
    print("\nTable 1")
    print(t1.to_string(index=False))

    long, labels = table2(df)
    long.to_csv(out / "table2_long.csv", index=False)
    for split in ("test", "val"):
        w = wide(long, split, labels)
        w.to_csv(out / f"table2_{split}_wide.csv")
        print(f"\nTable 2 ({split} set): positives per label and stratum; * = fewer than {MIN_POS} positives (descriptive only)")
        print(w.to_string())

    figure2(df, out)
    figure1(df, out)
    print("\nsaved tables and figures in", out)


if __name__ == "__main__":
    main()
