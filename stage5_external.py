"""stage5_external.py - exploratory external test of the BRSET-trained winner on mBRSET and IDRiD (Supplementary Tables S12 and S13).

Follows EXTERNAL_VALIDATION_PRESPEC.md (commit that file before running anything here). No retraining, no fine-tuning; the operating threshold, the
temperature and the conformal quantiles all come from BRSET validation only. Messidor-2 is not used (the dataset has no ground truth).

Steps (each can be run separately):
  1. check only (no model, no GPU): label files, image files found, graded counts, referable counts
       !"{sys.executable}" stage5_external.py --mbrset_dir "<...>" --idrid_dir "<...>" --out C:/brset_runs/stage5 --check_only
  2. inference (GPU, resumable) then analysis: same command without --check_only (needs --runs and --stage4)
       !"{sys.executable}" stage5_external.py --runs C:/brset_runs --stage4 C:/brset_runs/stage4 --mbrset_dir "<...>" --idrid_dir "<...>" --out C:/brset_runs/stage5
  3. analysis only (after step 2): add --analysis_only   (--n_boot 50 for a quick test)
Needs the images of IDRiD "B. Disease Grading" to be extracted (the label files are read from the zip if they are not extracted).
mBRSET: images in <mbrset_dir>/images, labels_mbrset.csv. Only aggregate statistics are written (no image-level output beyond keys, labels and logits).

Definitions (as in the pre-specification): referable DR = ICDR >= 2 (primary). Secondary variant: referable or suspected macular edema (mBRSET final_edema = yes;
IDRiD risk of macular edema = 2). Images without an ICDR grade are excluded and counted. The ensemble is the mean of the 5 sigmoids; threshold = BRSET validation
90%-sensitivity threshold of the ensemble; temperature scaling and class-conditional split conformal (alpha 0.10 and 0.05, quantiles from BRSET validation).
95% CIs: patient-level cluster bootstrap (mBRSET), image-level (IDRiD, no patient identifier), 2,000 replicates, seed 0; fewer than 30 positives, negatives
(or errors, for error detection) means descriptive only. No hypothesis tests.
"""
from __future__ import annotations
import argparse, io, json, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

import metrics as M
from paper_tables import DAG, T, cell, write
from stage4_conformal import build_q, sets
from stage4_lib import decompose_logits, load_split, pct, resamples

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
EPS, MIN_N, ALPHAS = 1e-6, 30, (0.10, 0.05)


# ----------------------------------------------------------------------------- labels and images
def index_images(root, must_contain=None):
    out = {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in IMG_EXT and (must_contain is None or any(m in str(p).lower() for m in must_contain)):
            out.setdefault(p.name.lower(), []).append(p)
    return out


def load_mbrset(d):
    d = Path(d); df = pd.read_csv(d / "labels_mbrset.csv"); n_all = len(df)
    idx = index_images(d / "images")
    df["path"] = [str(idx[f.lower()][0]) if f.lower() in idx else "" for f in df["file"]]
    info = dict(label_rows=n_all, patients=int(df["patient"].nunique()), icdr_missing=int(df["final_icdr"].isna().sum()),
                images_found=int((df["path"] != "").sum()), duplicated_names=int(sum(len(v) > 1 for v in idx.values())))
    g = df[df["final_icdr"].notna() & (df["path"] != "")].copy()
    out = pd.DataFrame(dict(key=g["file"].values, path=g["path"].values, patient_id=g["patient"].astype(int).astype(str).values,
                            icdr=g["final_icdr"].astype(int).values, y=(g["final_icdr"] >= 2).astype(int).values,
                            edema=(g["final_edema"] == "yes").astype(int).values, quality_ok=(g["final_quality"] == "yes").astype(int).values))
    out["y_alt"] = ((out["y"] == 1) | (out["edema"] == 1)).astype(int)
    return out, info


def load_idrid(d):
    d = Path(d); frames, src = [], []
    for sub, tag in (("training", "Training"), ("testing", "Testing")):
        csv = [p for p in d.rglob("*.csv") if sub in p.name.lower() and "label" in p.name.lower()]
        if csv:
            f = pd.read_csv(csv[0]); src.append(str(csv[0]))
        else:
            z = list(d.glob("B. Disease Grading*.zip"))
            assert z, f"no label file and no grading zip under {d}"
            with zipfile.ZipFile(z[0]) as zf:
                name = [n for n in zf.namelist() if sub in n.lower() and n.lower().endswith(".csv")][0]
                f = pd.read_csv(io.BytesIO(zf.read(name))); src.append(f"{z[0].name}::{name}")
        f.columns = [str(c).strip() for c in f.columns]
        f = f[["Image name", "Retinopathy grade", "Risk of macular edema"]].dropna(subset=["Image name"]); f["set"] = tag
        frames.append(f)
    lab = pd.concat(frames, ignore_index=True); lab["Image name"] = lab["Image name"].astype(str).str.strip()
    idx = index_images(d, must_contain=["original images"])
    paths = []
    for _, r in lab.iterrows():
        c = [p for k, v in idx.items() if k.rsplit(".", 1)[0] == r["Image name"].lower() for p in v if r["set"].lower() in str(p).lower()]
        paths.append(str(c[0]) if c else "")
    lab["path"] = paths
    info = dict(label_rows=len(lab), label_files=src, images_found=int((lab["path"] != "").sum()), icdr_missing=int(lab["Retinopathy grade"].isna().sum()))
    g = lab[lab["Retinopathy grade"].notna() & (lab["path"] != "")]
    out = pd.DataFrame(dict(key=(g["set"] + "_" + g["Image name"]).values, path=g["path"].values, patient_id=(g["set"] + "_" + g["Image name"]).values,
                            icdr=g["Retinopathy grade"].astype(int).values, y=(g["Retinopathy grade"] >= 2).astype(int).values,
                            edema=(g["Risk of macular edema"] == 2).astype(int).values, quality_ok=1))
    out["y_alt"] = ((out["y"] == 1) | (out["edema"] == 1)).astype(int)
    return out, info


def check(name, df, info):
    print(f"\n=== {name}\n  " + "\n  ".join(f"{k}: {v}" for k, v in info.items()))
    print(f"  usable images (graded and file found): {len(df)}; referable (ICDR >= 2): {int(df.y.sum())} ({df.y.mean() * 100:.1f}%); "
          f"referable or edema: {int(df.y_alt.sum())} ({df.y_alt.mean() * 100:.1f}%); patients/clusters: {df.patient_id.nunique()}")
    print("  ICDR counts:", df["icdr"].value_counts().sort_index().to_dict())
    if info["images_found"] < info["label_rows"] - info["icdr_missing"]:
        print("  WARNING: some graded labels have no image file; check the folder paths and that the images are extracted")


# ----------------------------------------------------------------------------- inference
def inference(a, name, df):
    import cv2, timm, torch
    from joblib import Parallel, delayed
    from data import _proc
    from train import build_model
    out = Path(a.out) / "ext_logits"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"{name}.npy"
    df.drop(columns=["path"]).to_csv(Path(a.out) / f"ext_labels_{name}.csv", index=False)
    if f.exists():
        return
    runs = Path(a.runs); win = json.load(open(a.winner or runs / "stage2" / "stage3_winner.json"))
    tag, prep = win["winner_tag"], win["winner_transform"]; assert prep == "green", prep
    base = f"dr_{tag}_{prep}"; c0 = json.load(open(runs / f"{base}_s0" / "config.json")); size = c0["size"]
    dev, models = "cuda", []
    for s in range(5):
        m = build_model(c0["arch"], 1, size, c0["drop"], c0["drop_path"], pretrained=False).to(dev)
        m.load_state_dict(torch.load(runs / f"{base}_s{s}" / "best.pt", map_location=dev)); m.eval()
        dc = timm.data.resolve_data_config({}, model=m)
        models.append((m, torch.tensor(dc["mean"], device=dev).view(1, 3, 1, 1), torch.tensor(dc["std"], device=dev).view(1, 3, 1, 1)))
    L, t0 = [[] for _ in range(5)], time.time()
    with torch.no_grad():
        for i in range(0, len(df), 128):
            arr = np.stack(Parallel(n_jobs=-1)(delayed(_proc)(p, "green", size) for p in df["path"].iloc[i:i + 128]))
            xb = torch.from_numpy(arr).to(dev).permute(0, 3, 1, 2).float() / 255.0
            for s, (m, mu, sd) in enumerate(models):
                L[s].append(m((xb - mu) / sd).float().cpu().numpy()[:, 0].astype(np.float64))
            print(f"  {name}: {min(i + 128, len(df))}/{len(df)} ({time.time() - t0:.0f}s)", flush=True)
    np.save(f, np.stack([np.concatenate(l) for l in L]))


# ----------------------------------------------------------------------------- analysis
def ens_logit(Z):
    Z = np.asarray(Z, np.float64)
    return np.log(expit(Z).mean(0)) - np.log(expit(-Z).mean(0))


def nll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


NAMES = ["auroc", "auprc", "sens", "spec", "ppv", "ece_raw", "brier_raw", "nll_raw", "ece_ts", "brier_ts", "nll_ts"] + \
        [f"{k}_{al}" for al in ("010", "005") for k in ("cov_all", "cov_pos", "cov_neg", "size", "empty")] + ["mean_ent", "err_rate", "err_auroc", "auroc_alt", "auprc_alt", "sens_alt", "spec_alt"]


def stats(y, ya, p, z, ent, ref, idx=None):
    if idx is not None:
        y, ya, p, z, ent = y[idx], ya[idx], p[idx], z[idx], ent[idx]
    r = dict.fromkeys(NAMES, np.nan)
    pred = p >= ref["thr"]; P, N = y.sum(), (1 - y).sum()
    if P == 0 or N == 0:
        return r
    r["auroc"], r["auprc"] = roc_auc_score(y, p), average_precision_score(y, p)
    r["sens"], r["spec"] = pred[y == 1].mean(), (~pred)[y == 0].mean()
    r["ppv"] = y[pred].mean() if pred.any() else np.nan
    pt = expit(z / ref["T"])
    for suf, q in (("raw", p), ("ts", pt)):
        r[f"ece_{suf}"], r[f"brier_{suf}"], r[f"nll_{suf}"] = M.ece_binary(y, q), float(np.mean((q - y) ** 2)), nll(y, q)
    lt = np.zeros(len(y), int)
    for al, key in zip(ALPHAS, ("010", "005")):
        S = sets(p, lt, ref["Q"][al])
        hit = S[np.arange(len(y)), y]
        r[f"cov_all_{key}"], r[f"cov_pos_{key}"], r[f"cov_neg_{key}"] = hit.mean(), hit[y == 1].mean(), hit[y == 0].mean()
        r[f"size_{key}"], r[f"empty_{key}"] = S.sum(1).mean(), (S.sum(1) == 0).mean()
    err = (pred != y).astype(int)
    r["mean_ent"], r["err_rate"] = ent.mean(), err.mean()
    if 0 < err.sum() < len(err):
        r["err_auroc"] = roc_auc_score(err, ent)
    if ya.sum() > 0 and (1 - ya).sum() > 0:
        r["auroc_alt"], r["auprc_alt"] = roc_auc_score(ya, p), average_precision_score(ya, p)
        r["sens_alt"], r["spec_alt"] = pred[ya == 1].mean(), (~pred)[ya == 0].mean()
    return r


def analyse(a):
    out = Path(a.out); (out / "paper").mkdir(parents=True, exist_ok=True)
    val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test")
    zv, yv = ens_logit(val["det_logit"]), val["y"].astype(int)
    pv = decompose_logits(val["det_logit"])[0]
    thr = M.thr_at_sensitivity(yv, pv, 0.90); Tm = M.fit_temperature(zv, yv)
    Q = {al: build_q(pv, yv, np.zeros(len(yv), int), al, MIN_N)[0]["class_conditional"] for al in ALPHAS}
    print(f"BRSET validation: threshold {thr:.4f} (expected 0.3319), temperature T = {Tm:.3f}, class-conditional quantiles "
          + ", ".join(f"alpha {al}: {Q[al][0].round(4).tolist()}" for al in ALPHAS))
    ref = dict(thr=thr, T=Tm, Q=Q)
    data = {}
    pt_, _, _ = decompose_logits(test["det_logit"])
    data["BRSET test"] = dict(y=test["y"].astype(int), ya=test["y"].astype(int), p=pt_, z=ens_logit(test["det_logit"]), ent=decompose_logits(test["det_logit"])[1],
                              cluster=np.asarray(test["patient_id"]), qual=1 - test["low_quality"].astype(int), has_q=True)
    for name in ("mBRSET", "IDRiD"):
        f = out / "ext_logits" / f"{name}.npy"
        if not f.exists():
            print(f"missing {f}; skipped"); continue
        lab = pd.read_csv(out / f"ext_labels_{name}.csv", dtype={"patient_id": str, "key": str}); Z = np.load(f)
        assert Z.shape[1] == len(lab), (name, Z.shape, len(lab))
        pe, ent = decompose_logits(Z)[0], decompose_logits(Z)[1]
        data[name] = dict(y=lab["y"].values, ya=lab["y_alt"].values, p=pe, z=ens_logit(Z), ent=ent, cluster=lab["patient_id"].values,
                          qual=lab["quality_ok"].values, has_q=(name == "mBRSET"))
    groups = []   # (label, dataset, mask)
    for k, d in data.items():
        groups.append((k, k, np.ones(len(d["y"]), bool)))
    if "mBRSET" in data:
        q = data["mBRSET"]["qual"]
        groups += [("mBRSET, quality flag yes", "mBRSET", q == 1), ("mBRSET, quality flag no", "mBRSET", q == 0)]
    rows, pt_stats = [], {}
    for lab, k, m in groups:
        d = data[k]; sub = {c: d[c][m] for c in ("y", "ya", "p", "z", "ent", "cluster")}
        n_img, n_pos, n_neg = int(m.sum()), int(sub["y"].sum()), int((1 - sub["y"]).sum())
        pt = stats(sub["y"], sub["ya"], sub["p"], sub["z"], sub["ent"], ref)
        rep = {n: [] for n in NAMES}
        for idx in resamples(sub["cluster"], a.n_boot, a.seed):
            r = stats(sub["y"], sub["ya"], sub["p"], sub["z"], sub["ent"], ref, idx)
            for n in NAMES:
                rep[n].append(r[n])
        n_err = int(round(pt["err_rate"] * n_img)) if np.isfinite(pt["err_rate"]) else 0
        for n in NAMES:
            desc = n_pos < MIN_N or n_neg < MIN_N or (n == "err_auroc" and n_err < MIN_N) or (n.endswith("_alt") and int(sub["ya"].sum()) < MIN_N)
            lo, hi = (np.nan, np.nan) if desc else pct(np.array(rep[n], float))
            rows.append(dict(group=lab, dataset=k, stat=n, estimate=pt[n], ci_lo=lo, ci_hi=hi, descriptive_only=desc, n_img=n_img,
                             n_clusters=len(set(sub["cluster"])), n_pos=n_pos, n_neg=n_neg, prevalence=n_pos / n_img))
        pt_stats[lab] = (n_img, len(set(sub["cluster"])), n_pos, n_pos / n_img)
        print(f"  done {lab}", flush=True)
    cd = pd.DataFrame(rows); cd.to_csv(out / "stage5_external_cells.csv", index=False)
    g = lambda lab, n: cd[(cd["group"] == lab) & (cd["stat"] == n)].iloc[0]

    def mk(name, title, cols, notes_extra):
        notes = ["Stage 3 winner (EfficientNet-B3, green channel, 5-seed ensemble), exploratory external test, no retraining. Positive prediction = ensemble probability at or above "
                 f"the BRSET validation threshold ({thr:.4f}). Temperature scaling (T = {Tm:.3f}) and class-conditional conformal quantiles come from BRSET validation. Referable DR = ICDR >= 2. "
                 "95% CIs: patient-level cluster bootstrap (BRSET test, mBRSET), image-level (IDRiD, no patient identifier); 2,000 replicates.",
                 f"{DAG} Descriptive only (fewer than {MIN_N} positives or negatives, or errors for error detection). Prevalence, grading protocol and device differ between datasets, "
                 "so PPV, ECE, Brier, NLL and marginal coverage are not read as better or worse performance; no hypothesis tests. " + notes_extra]
        t = T(name, title, ["Measure"] + cols, [4.4] + [3.6] * len(cols), notes); t.nlabel = 1
        return t
    SPEC = [("Sample", [("Images", "n_img", 0), ("Patients or clusters", "n_clusters", 0), ("Referable DR, n", "n_pos", 0), ("Prevalence, %", "prevalence", 1)]),
            ("Discrimination", [("AUROC", "auroc", 3), ("AUPRC", "auprc", 3)]),
            ("Fixed threshold, %", [("Sensitivity", "sens", 1), ("Specificity", "spec", 1), ("PPV", "ppv", 1)]),
            ("Calibration, uncalibrated", [("ECE, %", "ece_raw", 2), ("Brier x 100", "brier_raw", 2), ("NLL x 100", "nll_raw", 2)]),
            ("Calibration, BRSET temperature scaling", [("ECE, %", "ece_ts", 2), ("Brier x 100", "brier_ts", 2), ("NLL x 100", "nll_ts", 2)]),
            ("Conformal, alpha 0.10 (target 90%), %", [("Coverage, all", "cov_all_010", 1), ("Coverage, positives", "cov_pos_010", 1), ("Coverage, negatives", "cov_neg_010", 1), ("Mean set size", "size_010", 2), ("Empty sets", "empty_010", 1)]),
            ("Conformal, alpha 0.05 (target 95%), %", [("Coverage, all", "cov_all_005", 1), ("Coverage, positives", "cov_pos_005", 1), ("Coverage, negatives", "cov_neg_005", 1), ("Mean set size", "size_005", 2), ("Empty sets", "empty_005", 1)]),
            ("Uncertainty", [("Mean ensemble entropy x 100", "mean_ent", 2), ("Error rate, %", "err_rate", 2), ("Error-detection AUROC", "err_auroc", 3)]),
            ("Secondary label: referable or suspected macular edema", [("AUROC", "auroc_alt", 3), ("Sensitivity, %", "sens_alt", 1), ("Specificity, %", "spec_alt", 1)])]
    PCT = {"sens", "spec", "ppv", "ece_raw", "ece_ts", "prevalence", "err_rate", "sens_alt", "spec_alt"} | {f"{k}_{al}" for al in ("010", "005") for k in ("cov_all", "cov_pos", "cov_neg", "empty")}
    X100 = {"brier_raw", "nll_raw", "brier_ts", "nll_ts", "mean_ent"}

    def fill(t, cols):
        for title, items in SPEC:
            t.panel(title)
            for lbl, n, nd in items:
                vals = []
                for c in cols:
                    if n in ("n_img", "n_clusters", "n_pos", "prevalence"):
                        v = cd[cd["group"] == c].iloc[0][n]
                        vals.append(f"{v * 100:.1f}" if n == "prevalence" else f"{v:,.0f}")
                        continue
                    r = g(c, n); sc = 100 if (n in PCT or n in X100) else 1
                    vals.append(cell(r["estimate"] * sc, r["ci_lo"] * sc, r["ci_hi"] * sc, nd, desc=bool(r["descriptive_only"])))
                t.add(lbl, *vals)
    cols12 = [c for c in ("BRSET test", "mBRSET", "IDRiD") if c in data]
    t12 = mk("tableS12_paper", "Table S12. External test of the BRSET-trained winner on mBRSET and IDRiD (exploratory), next to the BRSET test split.", cols12, "")
    fill(t12, cols12); write(t12, out / "paper")
    if "mBRSET" in data:
        cols13 = ["mBRSET", "mBRSET, quality flag yes", "mBRSET, quality flag no"]
        t13 = mk("tableS13_paper", "Table S13. mBRSET by the dataset's final quality flag (exploratory).", cols13,
                 "The mBRSET quality flag is not defined like the BRSET flags, so this is not comparable with the BRSET low-quality group.")
        fill(t13, cols13); write(t13, out / "paper")
    print("\nExternal test summary (estimate, 95% CI)")
    for lab, _, _ in groups:
        n_img, ncl, npos, prev = pt_stats[lab]
        s = lambda n, sc=1, nd=3: (lambda r: f"{r['estimate'] * sc:.{nd}f} ({r['ci_lo'] * sc:.{nd}f}, {r['ci_hi'] * sc:.{nd}f})")(g(lab, n))
        print(f"  {lab}: images {n_img}, clusters {ncl}, referable {npos} ({prev * 100:.1f}%)\n    AUROC {s('auroc')}  AUPRC {s('auprc')}\n"
              f"    sens {s('sens', 100, 1)}  spec {s('spec', 100, 1)}  PPV {s('ppv', 100, 1)}\n"
              f"    ECE raw {s('ece_raw', 100, 2)}  after BRSET T {s('ece_ts', 100, 2)};  NLL x100 raw {s('nll_raw', 100, 2)}  after T {s('nll_ts', 100, 2)}\n"
              f"    conformal 0.10: coverage {s('cov_all_010', 100, 1)}, positives {s('cov_pos_010', 100, 1)}, negatives {s('cov_neg_010', 100, 1)}, size {g(lab, 'size_010')['estimate']:.2f}, empty {g(lab, 'empty_010')['estimate'] * 100:.1f}%\n"
              f"    conformal 0.05: coverage {s('cov_all_005', 100, 1)}, positives {s('cov_pos_005', 100, 1)}, negatives {s('cov_neg_005', 100, 1)}, size {g(lab, 'size_005')['estimate']:.2f}, empty {g(lab, 'empty_005')['estimate'] * 100:.1f}%\n"
              f"    error-detection AUROC {s('err_auroc')}   secondary label (with edema): AUROC {s('auroc_alt')}, sens {s('sens_alt', 100, 1)}, spec {s('spec_alt', 100, 1)}")
    print("\nsaved Table S12 and S13 files in", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default="stage5")
    ap.add_argument("--mbrset_dir"); ap.add_argument("--idrid_dir"); ap.add_argument("--winner", default=None)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check_only", action="store_true"); ap.add_argument("--analysis_only", action="store_true")
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    if not a.analysis_only:
        sets_ = {}
        if a.mbrset_dir: sets_["mBRSET"] = load_mbrset(a.mbrset_dir)
        if a.idrid_dir: sets_["IDRiD"] = load_idrid(a.idrid_dir)
        for k, (df, info) in sets_.items():
            check(k, df, info)
        if a.check_only:
            return
        for k, (df, info) in sets_.items():
            inference(a, k, df)
    analyse(a)


if __name__ == "__main__":
    main()
