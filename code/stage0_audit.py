"""stage0_audit.py - E0.1 data audit: duplicates and near-duplicates, patient/camera overlap, label consistency, missing values.

    !"{sys.executable}" stage0_audit.py --out C:/brset_runs/stage0

Needs the same environment variables as the rest of the pipeline (BRSET_ROOT, BRSET_LABELS, BRSET_CACHE) and
splits/split_seed42.csv. Reads the cached 384 px RGB array (row i of the cache = row i of the labels file).

Near-duplicate method (no model involved):
  every image -> 96x96 green channel -> band-pass filtered inside the field of view only (removes global
  illumination, keeps vessel and lesion structure, ignores the dark outline) -> unit length. The dot product of
  two such vectors is their correlation. (A first version that did not mask the outline gave meaningless
  correlations of 0.99 for clearly different images; the reference line printed at the end guards against this.)
  A pair is reported when correlation >= 0.90. Pairs are then classed by whether the two images belong to the same
  patient and whether they fall in different splits (cross-split pairs of DIFFERENT patients are the leakage risk).
Writes: e01_near_duplicate_pairs.csv, e01_summary.txt, e01_top_cross_patient_pairs.png (visual check).
"""
from __future__ import annotations
import argparse, hashlib, os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THRESHOLDS = (0.90, 0.95, 0.98, 0.99)
FINDINGS = ["diabetic_retinopathy", "macular_edema", "scar", "nevus", "amd", "vascular_occlusion",
            "hypertensive_retinopathy", "drusen", "hemorrhage", "retinal_detachment",
            "myopic_fundus", "increased_cup_disc", "other"]


def load(a):
    df = pd.read_csv(Path(a.root) / a.labels)
    df.columns = [c.strip().lower() for c in df.columns]
    if "drusens" in df.columns:
        df = df.rename(columns={"drusens": "drusen"})
    sp = pd.read_csv(a.split_file)
    n = len(df)
    df = df.merge(sp, on="patient_id", how="left")
    assert len(df) == n and df["split"].notna().all()
    return df


def features(cache, size=96, chunk=512):
    """Green channel, band-pass (fine Gaussian minus coarse Gaussian) computed ONLY inside the field of view
    (mask-normalised blur), border of the field of view eroded away and set to zero. The shared dark outline of
    the cropped photographs therefore contributes nothing to the similarity."""
    x = np.load(cache, mmap_mode="r")
    n = x.shape[0]
    F = np.zeros((n, size * size), np.float32)
    md5 = []
    k = np.ones((3, 3), np.uint8)
    for s in range(0, n, chunk):
        blk = np.asarray(x[s:s + chunk])
        for j, img in enumerate(blk):
            md5.append(hashlib.md5(img.tobytes()).hexdigest())
            m = cv2.resize((img.sum(2) > 30).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
            m = (m > 0.99).astype(np.uint8)
            m = cv2.erode(m, k, iterations=4).astype(np.float32)             # drop the rim of the field of view
            g = cv2.resize(img[..., 1], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)

            def mblur(sig):
                return cv2.GaussianBlur(g * m, (0, 0), sig) / (cv2.GaussianBlur(m, (0, 0), sig) + 1e-6)
            d = (mblur(1.0) - mblur(5.0)) * m
            v = d.ravel()
            F[s + j] = v / (np.linalg.norm(v) + 1e-8)
        print(f"  features {min(s + chunk, n)}/{n}", flush=True)
    return F, np.array(md5)


def similar_pairs(F, thr=0.90, block=1024):
    n = len(F)
    I, J, C = [], [], []
    for s in range(0, n, block):
        S = F[s:s + block] @ F.T
        ii, jj = np.where(S >= thr)
        keep = (ii + s) < jj                                  # upper triangle only
        I.append(ii[keep] + s); J.append(jj[keep]); C.append(S[ii[keep], jj[keep]])
    return pd.DataFrame({"i": np.concatenate(I), "j": np.concatenate(J), "corr": np.concatenate(C).astype(float)})


def show(df, F_cache, pairs, path, k=8):
    x = np.load(F_cache, mmap_mode="r")
    pairs = pairs.head(k)
    if pairs.empty:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(4.4, 2.2 * len(pairs)))
    axes = np.atleast_2d(axes)
    for r, (_, p) in enumerate(pairs.iterrows()):
        for c, idx in enumerate((int(p.i), int(p.j))):
            axes[r, c].imshow(x[idx]); axes[r, c].axis("off")
            axes[r, c].set_title(f"{df.image_id.iloc[idx]} ({df.split.iloc[idx]})", fontsize=6)
        axes[r, 0].text(-0.05, 0.5, f"r={p['corr']:.3f}", transform=axes[r, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BRSET_ROOT", "data/brset"))
    ap.add_argument("--labels", default=os.environ.get("BRSET_LABELS", "labels.csv"))
    ap.add_argument("--split_file", default="splits/split_seed42.csv")
    ap.add_argument("--cache", default=os.path.join(os.environ.get("BRSET_CACHE", "brset_cache"), "rgb_384.npy"))
    ap.add_argument("--out", default="stage0")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load(a)
    log = []

    def say(s=""):
        print(s); log.append(s)

    # ------------------------------------------------ 1. identifiers and missing values
    say(f"rows: {len(df):,}   unique image_id: {df.image_id.nunique():,}   unique patient_id: {df.patient_id.nunique():,}")
    say(f"duplicated image_id values: {int(df.image_id.duplicated().sum())}")
    say(f"fully duplicated label rows: {int(df.duplicated().sum())}")
    miss = df.isna().sum()
    miss = miss[miss > 0]
    say("\ncolumns with missing values (images): " + (", ".join(f"{k}={v}" for k, v in miss.items()) or "none"))
    pat = df.groupby("patient_id")
    for col in ("patient_age", "patient_sex"):
        if col in df:
            nun = pat[col].nunique(dropna=True)
            say(f"patients whose {col} differs between their images: {int((nun > 1).sum())}")
    if "exam_eye" in df:
        dup_eye = df.groupby(["patient_id", "exam_eye"]).size()
        say(f"patient-eye combinations with more than one image: {int((dup_eye > 1).sum())} "
            f"(max {int(dup_eye.max())} images for one patient-eye)")
        say("exam_eye values: " + str(df.exam_eye.value_counts(dropna=False).to_dict()))
    if "patient_age" in df:
        say(f"patient_age range: {df.patient_age.min()} to {df.patient_age.max()}")

    # ------------------------------------------------ 2. label consistency
    say("\nlabel consistency")
    if "dr_icdr" in df:
        say("DR_ICDR values: " + str(df.dr_icdr.value_counts(dropna=False).sort_index().to_dict()))
    sd = next((c for c in df.columns if "sdrg" in c), None)
    if sd and "dr_icdr" in df:
        say(f"\n{sd} (rows) vs dr_icdr (columns):")
        say(pd.crosstab(df[sd], df.dr_icdr).to_string())
    if "diabetic_retinopathy" in df and "dr_icdr" in df:
        say("\ndiabetic_retinopathy finding flag (rows) vs ICDR > 0 (columns):")
        say(pd.crosstab(df.diabetic_retinopathy, (df.dr_icdr > 0).astype(int)).to_string())
    if "macular_edema" in df and "dr_icdr" in df:
        say("\nmacular_edema flag (rows) vs ICDR grade (columns):")
        say(pd.crosstab(df.macular_edema, df.dr_icdr).to_string())
    if "diabetes" in df and "dr_icdr" in df:
        say("\nICDR > 0 by recorded diabetes status:")
        say(pd.crosstab(df.diabetes.astype(str), (df.dr_icdr > 0).astype(int)).to_string())
    flags = [c for c in ("focus", "illumination", "image_field", "artifacts") if c in df]
    for c in flags:
        say(f"{c} values: {df[c].value_counts(dropna=False).sort_index().to_dict()}")
    bad = [c for c in FINDINGS if c in df and not set(df[c].dropna().unique()) <= {0, 1}]
    say("finding columns with values other than 0/1: " + (", ".join(bad) or "none"))

    # ------------------------------------------------ 3. patients across cameras
    cams = df.groupby("patient_id").camera.nunique()
    multi = cams[cams > 1].index
    say(f"\npatients imaged with more than one camera: {len(multi)}; their splits: "
        f"{df[df.patient_id.isin(multi)].groupby('patient_id').split.first().value_counts().to_dict()}")
    say("patients in more than one centre: cannot be checked (the labels file has no centre column)")

    # ------------------------------------------------ 4. exact and near-duplicate images
    say("\nnear-duplicate search (cached 384 px RGB)")
    F, md5 = features(a.cache)
    assert len(F) == len(df), "cache rows differ from label rows"
    ex = pd.Series(md5).duplicated(keep=False)
    say(f"images whose pixels are identical to another image: {int(ex.sum())}")
    pairs = similar_pairs(F, THRESHOLDS[0])
    if pairs.empty:
        say(f"pairs with correlation >= {THRESHOLDS[0]}: 0")
        say("no near-duplicate pairs found")
    else:
        pairs["image_i"] = df.image_id.values[pairs.i]; pairs["image_j"] = df.image_id.values[pairs.j]
        pairs["patient_i"] = df.patient_id.values[pairs.i]; pairs["patient_j"] = df.patient_id.values[pairs.j]
        pairs["split_i"] = df.split.values[pairs.i]; pairs["split_j"] = df.split.values[pairs.j]
        pairs["same_patient"] = pairs.patient_i == pairs.patient_j
        pairs["cross_split"] = pairs.split_i != pairs.split_j
        for lab in ("dr_icdr", "camera"):
            if lab in df:
                pairs[f"{lab}_i"] = df[lab].values[pairs.i]; pairs[f"{lab}_j"] = df[lab].values[pairs.j]
        pairs = pairs.sort_values("corr", ascending=False)
        pairs.to_csv(out / "e01_near_duplicate_pairs.csv", index=False)
        rows = []
        for t in THRESHOLDS:
            p = pairs[pairs["corr"] >= t]
            rows.append({"corr >=": t, "pairs": len(p), "same patient": int(p.same_patient.sum()),
                         "different patients": int((~p.same_patient).sum()),
                         "different patients, different splits (leakage risk)": int((~p.same_patient & p.cross_split).sum())})
        say(pd.DataFrame(rows).to_string(index=False))
        risk = pairs[~pairs.same_patient & pairs.cross_split]
        show(df, a.cache, risk if len(risk) else pairs[~pairs.same_patient], out / "e01_top_cross_patient_pairs.png")
        say("\ntop 10 pairs:")
        say(pairs[["image_i", "image_j", "corr", "same_patient", "split_i", "split_j"]].head(10).to_string(index=False))
        # reference: typical correlation of random different-patient pairs
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(F), 20000), rng.integers(0, len(F), 20000)
    ok = df.patient_id.values[i] != df.patient_id.values[j]
    r = np.einsum("ij,ij->i", F[i[ok]], F[j[ok]])
    say(f"\nreference: correlation of 20,000 random pairs from different patients: median {np.median(r):.3f}, "
        f"99.9th percentile {np.percentile(r, 99.9):.3f}, max {r.max():.3f}")
    (out / "e01_summary.txt").write_text("\n".join(log), encoding="utf-8")
    say("\nsaved e01_summary.txt (and e01_near_duplicate_pairs.csv, e01_top_cross_patient_pairs.png when pairs exist) in " + str(out))


if __name__ == "__main__":
    main()
